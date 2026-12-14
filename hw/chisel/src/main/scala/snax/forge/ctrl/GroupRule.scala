package snax.forge.ctrl

import chisel3._
import chisel3.util._

/** One unit of a group's description (`accelerator.json`): its name, its timing (L, II, span), its outer inputs (the
  * streamer's ports it reads), its T when fixed at design time (`params.T`; 1 for a unit without a fold), else None: a
  * JOB_BEATS read live from the csr; `linked`, the positions among its inputs (in port order) that no outer port takes,
  * each fed by one link (snax_group.cpp's inputs left ""); `seeded`, its last outer input a fold's seed, one beat per
  * job; `rows`, a bank's rows R (1 without one); `hold`, its outer inputs read once a row and kept; `carry`, its seed
  * carried, 0 on its first CARRY jobs; `holdBeats`, a unit without a bank whose held inputs are kept for its HOLD_BEATS
  * firings (the csr's); `seedParts`, its seed held (0: not held), a register loaded in that many parts once every
  * SEED_JOBS jobs (the csr's), `seedAhead` the next load's parts popped into a second register during the jobs before
  * it; `drainParts`, its outer output drained (0: not drained) from a register in at most that many parts a result, the
  * run's from the csr's.
  */
case class UnitDesc(
  name:       String,
  latency:    Int,
  ii:         Int,
  span:       Int,
  inputs:     Int,
  fixedT:     Option[Int],
  linked:     Seq[Int] = Nil,
  seeded:     Boolean  = false,
  rows:       Int      = 1,
  hold:       Seq[Int] = Nil,
  carry:      Boolean  = false,
  holdBeats:  Boolean  = false,
  seedParts:  Int      = 0,
  seedAhead:  Boolean  = false,
  drainParts: Int      = 0
) {
  require(latency                    >= 0, s"$name: latency must be 0 or more, got $latency")
  require(ii                         >= 1, s"$name: ii must be 1 or more, got $ii")
  require(span                       >= 1, s"$name: span must be 1 or more, got $span")
  require(inputs                     >= 0, s"$name: inputs must be 0 or more, got $inputs")
  require(!seeded || inputs          >= 1, s"$name: a seeded unit's seed is one of its outer inputs")
  require(rows                       >= 1, s"$name: rows must be 1 or more, got $rows")
  require(rows == 1 || !fixedT.contains(1), s"$name: a bank of $rows rows has T above 1")
  require(
    hold.isEmpty || rows > 1 || holdBeats,
    s"$name: inputs $hold held, but it has neither a bank nor HOLD_BEATS; a hold counts the bank's rows or H"
  )
  require(!holdBeats || (rows == 1   && hold.nonEmpty), s"$name: HOLD_BEATS is a unit's without a bank that holds")
  require(
    hold.forall(j => 0 <= j && j < inputs - (if (seeded) 1 else 0)),
    s"$name: inputs $hold held are not outer inputs of its own (not its seed)"
  )
  require(!carry || seeded, s"$name: a carried seed is a seeded unit's")
  require(
    seedParts == 0 || (seedParts > 0 && seeded && rows == 1 && !carry),
    s"$name: seed_parts $seedParts; a held seed is a seeded unit's, not a bank's nor carried, in one part or more"
  )
  require(!seedAhead || seedParts > 0, s"$name: a seed loaded ahead is a held seed's (seed_parts 1 or more)")
  require(
    drainParts                       >= 0      && (drainParts == 0 || rows == 1),
    s"$name: drain_parts $drainParts; a drained output is not a bank's, in one part or more"
  )
}

/** A link of a group, by unit index (SnaxGroupRule's Link): unit `from`'s output into input `toInput` of unit `to` (its
  * position among that unit's inputs; the datapaths use it, the rule does not); `depth` 0 a wire, >= 1 a buffer of that
  * many beats (`LinkBuffer`); `hold`, a buffer into a bank's held input, taken once a row.
  */
case class Link(from: Int, to: Int, toInput: Int, depth: Int, hold: Boolean = false)

/** A fork's buffered branch (SnaxGroupRule's ForkLink): fork `fork`'s beat (its index among the description's forks)
  * through a ring of `depth` >= 1 beats (`LinkBuffer`) into input `toInput` of unit `to`, after every unit of the fork.
  */
case class ForkLink(fork: Int, to: Int, toInput: Int, depth: Int)

/** A halo (SnaxGroupRule's Halo): unit `to`'s window taps cut from one stream by a halo link of `held` H beats, its
  * first tap's: `input` the unit's outer input j (its reader's or its slicer's), None its one in-edge. Its later taps
  * are no inputs of the rule's: the datapath wires them from the halo link.
  */
case class HaloDesc(to: Int, input: Option[Int], held: Int)

/** A group's description: its units, the links between them and its forks, a graph (SnaxGroupRule's `configure()`). One
  * or more chains, each the units whose links lead to a sink, the unit without an out-edge, which owns one outer
  * output. A unit may take links on several of its inputs (a join, one link an input): its input has a beat when every
  * one offers, and each producer gives one result a firing of it, so a chain is a tree of links ending at its sink;
  * branches into a join behind one fork fire alike (LOWER checks it), one with a shorter latency waiting, frozen, for
  * the other. A unit with two out-edges (a fork of links), two links into one input, a cycle and chains no fork joins
  * are refused, with SnaxGroupRule's reasons. A fork is the units one reader's outer input feeds, the heads of chains,
  * each of span 1; `forkLinks` give a fork's beat through a buffer to a unit further down a chain, or the head of
  * another, whose chain it joins (a fork may then have one unit). A held link goes into a bank. From it: each unit's
  * in-edges and out-edges, the units in topological order (Kahn's, the lowest index first among the units ready; the
  * head first), the units owning the outer outputs, the sinks in unit order (`output` the first), and each unit's
  * chain, its sink's place among them.
  */
case class GroupDesc(
  name:      String,
  units:     Seq[UnitDesc],
  links:     Seq[Link],
  forks:     Seq[Seq[Int]] = Nil,
  forkLinks: Seq[ForkLink] = Nil,
  halos:     Seq[HaloDesc] = Nil
) {
  require(units.nonEmpty, s"group $name: no unit")

  /** Each input fed inside the group, by a link or a fork link, as (unit, input). */
  private val fed: Seq[(Int, Int)] = links.map(e => e.to -> e.toInput) ++ forkLinks.map(e => e.to -> e.toInput)
  for ((e, i) <- links.zipWithIndex) {
    require(
      Seq(e.from, e.to).forall(units.indices.contains) && e.depth >= 0,
      s"group $name: link $i: no such unit, or a depth below 0"
    )
    require(
      !e.hold || (units(e.to).rows > 1                 && e.depth >= 1),
      s"group $name: link $i: held, but ${units(e.to).name} has ${units(e.to).rows} row(s) and the link depth " +
        s"${e.depth}; a held link is a buffer into a bank"
    )
  }
  for ((e, i) <- forkLinks.zipWithIndex)
    require(
      forks.indices.contains(e.fork) && units.indices.contains(e.to) && e.depth >= 1,
      s"group $name: fork link $i: no such fork or unit, or a depth below 1; a fork's branch to a unit down a chain " +
        "is a buffer of depth 1 or more"
    )

  /** Per unit its in-edges and its out-edges, by link index. */
  val ins:  Seq[Seq[Int]] = units.indices.map(k => links.indices.filter(links(_).to == k))
  val outs: Seq[Seq[Int]] = units.indices.map(k => links.indices.filter(links(_).from == k))
  for (k           <- units.indices) {
    require(
      outs(k).size <= 1,
      s"group $name: unit $k has ${outs(k).size} out-edges (a fork of links): a unit gives its results to one link"
    )
    val into  = ins(k).map(links(_).toInput)
    val twice = into.zipWithIndex.collectFirst { case (j, a) if into.drop(a + 1).contains(j) => j }
    require(twice.isEmpty, s"group $name: unit $k: two links into its input ${twice.get}; each input has one")
  }
  for (((k, j), i) <- fed.zipWithIndex) {
    val what = if (i < links.size) s"link $i" else s"fork link ${i - links.size}"
    require(
      units(k).linked.contains(j) && !fed.take(i).contains(k -> j),
      s"group $name: $what: ${units(k).name}'s input $j is not an input left to a link, or another link feeds it"
    )
  }
  for {
    (u, k)         <- units.zipWithIndex
    j              <- u.linked
  } require(fed.contains(k -> j), s"group $name: ${u.name}'s input $j: no link feeds it")

  /** The units in topological order, the head first. */
  val order: Seq[Int] = {
    val need  = Array.tabulate(units.size)(ins(_).size)
    val ready = scala.collection.mutable.ArrayBuffer.from(units.indices.filter(need(_) == 0))
    var r     = 0
    while (r < ready.size) {
      for (i <- outs(ready(r))) {
        need(links(i).to) -= 1
        if (need(links(i).to) == 0) ready += links(i).to
      }
      r += 1
    }
    ready.toSeq
  }
  require(order.size == units.size, s"group $name: the links form a cycle")

  /** The units owning the outer outputs, the chains' sinks, in unit order (their JOBS' order); per unit its chain, the
    * place of its sink there.
    */
  val outputs: Seq[Int] = units.indices.filter(outs(_).isEmpty)
  val chain:   Seq[Int] = units.indices.map { k =>
    var x = k
    while (outs(x).nonEmpty) x = links(outs(x).head).to
    outputs.indexOf(x)
  }
  for ((f, i) <- forks.zipWithIndex) {
    require(
      f.nonEmpty && f.size + forkLinks.count(_.fork == i) >= 2 && f.distinct.size == f.size,
      s"group $name: a fork gives one input to two or more units"
    )
    for (k <- f)
      require(
        units.indices.contains(k) && ins(k).isEmpty && units(k).span == 1,
        s"group $name: fork: unit $k is not a chain's head of span 1"
      )
  }
  private val joined = {
    val root = Array.tabulate(outputs.size)(identity)
    def find(o: Int): Int = if (root(o) == o) o else find(root(o))
    for {
      f <- forks
      k <- f.tail
    } root(find(chain(k))) = find(chain(f.head))
    // a fork's buffered branch joins its consumer's chain as a unit of the fork does
    for (e <- forkLinks) root(find(chain(e.to))) = find(chain(forks(e.fork).head))
    outputs.indices.map(find)
  }
  require(
    joined.distinct.size == 1,
    s"group $name: the chains ending at ${outputs.map(units(_).name).mkString(" and ")}: no fork joins them; a " +
      "group's chains share an input"
  )

  for ((e, i) <- forkLinks.zipWithIndex)
    require(
      forks(e.fork).forall(k => order.indexOf(e.to) > order.indexOf(k)),
      s"group $name: fork link $i: unit ${e.to} is not after the fork's units in the chain"
    )

  for (h <- halos) {
    val what = s"group $name: halo on unit ${h.to}"
    require(units.indices.contains(h.to), s"$what: no such unit")
    val u    = units(h.to)
    require(halos.count(_.to == h.to) == 1, s"$what: a second halo; a unit takes one")
    require(h.held >= 1, s"$what: held ${h.held}; a halo link holds 1 beat or more")
    require(
      u.span == 1  && u.rows == 1,
      s"$what: span ${u.span}, rows ${u.rows}; a halo's taps are wires read in its load's cycle, into a unit of " +
        "span 1 and no bank"
    )
    h.input match {
      case None    =>
        require(
          ins(h.to).nonEmpty && !links(ins(h.to).head).hold,
          s"$what: fed by a link, but ${u.name} has no in-edge, or a held one"
        )
      case Some(j) =>
        require(
          0 <= j && j < u.inputs - (if (u.seeded) 1 else 0),
          s"$what: input $j is not an outer input of its own (not its seed), nor its link"
        )
    }
  }

  /** Per unit its halo, if any. */
  def haloOf(k: Int): Option[HaloDesc] = halos.find(_.to == k)

  /** Whether link i feeds a halo's first tap. */
  def haloEdge(i: Int): Boolean = halos.exists(h => h.input.isEmpty && ins(h.to) == Seq(i))

  /** Per unit the fork links into it, by index; whether a held link goes into it (its `take`). */
  val forkIns: Seq[Seq[Int]] = units.indices.map(k => forkLinks.indices.filter(forkLinks(_).to == k))
  val holding: Seq[Boolean]  = units.indices.map(k => ins(k).exists(links(_).hold))

  /** The head, the first unit in topological order; the unit owning the first outer output. */
  val head:   Int = order.head
  val output: Int = outputs.head
  require(units(head).inputs >= 1, s"group $name: the head ${units(head).name} has no outer input")
  for ((u, k) <- units.zipWithIndex if u.rows > 1 || u.carry)
    require(
      outs(k).isEmpty,
      s"group $name: ${u.name}, ${if (u.carry) "its seed carried" else s"a bank of ${u.rows} rows"}, is a chain's sink"
    )

  for ((u, k) <- units.zipWithIndex if u.drainParts > 0)
    require(outs(k).isEmpty, s"group $name: ${u.name}, its output drained, is a chain's sink")
  // NB (D236): a seed loaded ahead counts its run's jobs as a product of the units' T after it, which a held link
  // would divide by its bank's ROWS
  for {
    (u, k)    <- units.zipWithIndex if u.seedAhead
    j         <- chainAfter(k)
  }
    require(!ins(j).exists(links(_).hold), s"group $name: ${u.name}'s seed loaded ahead, a held link after it")

  /** The units after k down its chain, nearest first. */
  def chainAfter(k: Int): Seq[Int] =
    outs(k).headOption.map(i => links(i).to).map(s => s +: chainAfter(s)).getOrElse(Nil)

  /** The banked units, the units with a carried seed, those with a held seed and those holding without a bank, in unit
    * order: their ROWS, CARRY, SEED_JOBS and HOLD_BEATS in the settings; the units whose output is drained, their run's
    * parts.
    */
  val banks:     Seq[Int] = units.indices.filter(units(_).rows > 1)
  val carried:   Seq[Int] = units.indices.filter(units(_).carry)
  val heldSeeds: Seq[Int] = units.indices.filter(units(_).seedParts > 0)
  val holders:   Seq[Int] = units.indices.filter(units(_).holdBeats)
  val drained:   Seq[Int] = units.indices.filter(units(_).drainParts > 0)

  /** The settings its control unit reads from the csr, `bits` the job_width. */
  def settings(bits: Int): GroupSettings =
    new GroupSettings(
      open.size,
      bits,
      outputs.size,
      banks.map(units(_).rows),
      carried.size,
      holders.size,
      heldSeeds.size,
      drained.map(units(_).drainParts)
    )

  /** The units whose T is a JOB_BEATS (the csr's, read live), in unit order. */
  def open: Seq[UnitDesc] = units.filter(_.fixedT.isEmpty)

  /** The links that are buffers (depth >= 1), by link index: the ones with enables (a wire has none). */
  def buffers: Seq[Int] = links.indices.filter(links(_).depth > 0)

  /** Unit k's enables to its datapath. */
  def enables(k: Int): UnitEnables =
    new UnitEnables(
      units(k).span,
      units(k).rows,
      units(k).carry,
      holding(k),
      units(k).seedParts,
      units(k).seedAhead,
      units(k).drainParts
    )
}

/** A Decoupled port split in two: its data goes to the datapath, its valid and ready to the controller. */
class Handshake extends Bundle {
  val valid = Input(Bool())
  val ready = Output(Bool())
}

/** A unit's enables to its datapath (`ctrl` -> `<tag>_datapath`, the catalogue's pins), and what it gives: `fire` (a
  * beat taken from every input; at span > 1 the last lane's read; a plain Mac's `en` too), `first` (the beat fired or
  * read is its job's first, d = 0), `read` and `lane` (lane `lane` read in place, at every span: at span 1 the read is
  * the firing), `adv` (its pipeline advances: not frozen) and `give` (a result pushed into its link or the outer
  * output); a bank's (`rows` > 1) `row`, the row its firing adds into, and `drain`, the row its output shows; a carried
  * seed's `useSeed`, its seed given to the datapath, else 0; with a held link into it (`held`), `take`, its held link's
  * beat taken into the hold register (a firing at row 0); with a held seed of P `seedParts`, `pop`, a part of its seed
  * taken from its reader into the seed's register, and `part`, which (0 to P − 1); loaded ahead, `swap`, the next
  * load's register made the seed (by its first job's first firing, which takes it); with a drained output of at most P
  * parts, `send`, a part of its register to the writer, and `dpart`, which (0 to P − 1).
  */
class UnitEnables(
  span:       Int,
  rows:       Int     = 1,
  carry:      Boolean = false,
  held:       Boolean = false,
  seedParts:  Int     = 0,
  seedAhead:  Boolean = false,
  drainParts: Int     = 0
) extends Bundle {
  val fire    = Output(Bool())
  val first   = Output(Bool())
  val read    = Output(Bool())
  val lane    = Output(UInt(log2Ceil(span).W))
  val adv     = Output(Bool())
  val give    = Output(Bool())
  val row     = Option.when(rows > 1)(Output(UInt(log2Ceil(rows).W)))
  val drain   = Option.when(rows > 1)(Output(UInt(log2Ceil(rows).W)))
  val useSeed = Option.when(carry)(Output(Bool()))
  val take    = Option.when(held)(Output(Bool()))
  val pop     = Option.when(seedParts > 0)(Output(Bool()))
  val part    = Option.when(seedParts > 0)(Output(UInt((log2Ceil(seedParts) max 1).W)))
  val swap    = Option.when(seedAhead)(Output(Bool()))
  val send    = Option.when(drainParts > 0)(Output(Bool()))
  val dpart   = Option.when(drainParts > 0)(Output(UInt((log2Ceil(drainParts) max 1).W)))
}

/** A halo's enables: `load` (`HaloLink`'s pin: a fill, steady or flush load) and `zero` (a flush load, its input zeros
  * in the source's place).
  */
class HaloEnables extends Bundle {
  val load = Output(Bool())
  val zero = Output(Bool())
}

/** A buffer's enables (`LinkBuffer`'s pins) and its occupancy after the cycle. */
class LinkEnables(depth: Int) extends Bundle {
  val load      = Output(Bool())
  val wslot     = Output(UInt(log2Ceil(depth).W))
  val rslot     = Output(UInt(log2Ceil(depth).W))
  val occupancy = Output(UInt(log2Ceil(depth + 1).W))
}

/** The control model of a group (the Control of CONTRACTS, "Accelerator RTL spec"): the same rule as SnaxGroupRule
  * (snax-gvsoc's `snax/snax_group.hpp`), a register only for what a firing changes (the rules at the top of the class),
  * over datapaths of data and enables only. Not a module: it builds its registers and logic in the module that makes it
  * (`GroupCtrl`, `<tag>_<group>_ctrl`), which drives `io.config` (a start that runs: `GroupCtrl` refuses a start while
  * busy and ends the empty run itself), `io.settings` (the csr's JOBS and JOB_BEATS, wires held constant through the
  * run), the outer valids and `io.out.ready`, and reads the rest. Its per-unit signals are named after the unit
  * (`<unit>_fire`, `<unit>_job_beats_counter`, ...).
  *
  * A start of JOBS and each unit's T: the sink gives R = JOBS results, and a unit k before its successor s gives R_k =
  * R_s · T_s (each firing of s takes one of k's results), one on every T_k-th firing (its job_beats_counter at d_k + 1
  * \= T_k), so it fires n_k = R_k · T_k times. JOBS 0 or any T 0 is the empty run, which `GroupCtrl` ends without
  * starting this. Busy from the cycle after the start to the run's last cycle E, the sink's R-th push, where `done` is
  * high.
  *
  * Each cycle is decided in two passes over the units in topological order, as `SnaxGroupRule::step()`: forward, what
  * each unit offers on its output whatever its room (its head, or at L 0 a firing that gives), so each knows whether
  * its input has a beat (its outer valids and every in-edge's offer: a wire its producer's offer, a buffer occupancy >
  * 0); backward, in reverse order, its room (its outer output's ready if it owns it, and every out-edge's take: a wire
  * its consumer's firing, a buffer occupancy < D or that firing), whether it is frozen (its head, or at L 0 a giving
  * firing, has no room), fires and reads. The outer ports' join is per unit: input j's ready is its unit's firing,
  * which needs every one of that unit's outer valids; a seeded unit's seed (its last outer input) only on its job's
  * first beat (fire = a.valid ∧ (¬first ∨ seed.valid)), and its ready is that firing (seed.ready = fire ∧ first). The
  * outer output's valid is its owner's offer, never its ready's. `cls` is the cycle's class, judged at the owner, as
  * the run line counts it: busy 0, stall_in 1, stall_out 2, flush 3. `last`: the sink's next push is the run's last
  * result (the done formula without the push), for a packed outer output's `FifoPacker`.
  *
  * Several chains: each its own JOBS (`io.settings`' first, then `more`), its sink its own outer output (`io.out`, then
  * `io.rest`) and `last` (`io.lasts`); stall_out when any sink is frozen; done when every chain has ended, a chain
  * ending at its sink's last push and staying ended (its counters at their ends, its pipeline empty) until the next
  * start. A forked input's units fire together: the cycle is decided once with no unit held (the free pass,
  * `<unit>_free_*`), and a unit of a fork that would fire there is held when another cannot (in the free pass), then
  * decided again with it held, as SnaxGroupRule's step() does; every chain is joined to the others by forks, so one
  * unit that cannot fire holds every fork's.
  *
  * A bank (`rows` R > 1, a chain's sink): its row ρ (`<unit>_row`, the beat mod ROWS, the csr's) is its only register
  * beyond the counters; `first` on a job's first ROWS firings (d < ROWS), a result on each of its last ROWS (d + ROWS ≥
  * T), d and the jobs digit wrapping and counting at d + 1 = T; the `Mac`'s `row` is ρ and its `drain` the row before
  * (ROWS − 1 at 0). Seeded, its seed is needed and ready on `first`, a beat a row. A held input needs its beat, and is
  * ready, only at ρ = 0. A carried seed is taken every job as any seed; `useSeed` = (its jobs counter ≥ CARRY) for the
  * wrapper, a comparison.
  *
  * A unit without a bank that holds (`holdBeats`): its count (`<unit>_hold_count`, its firings mod HOLD_BEATS, the
  * csr's) is a register of its own; a held input needs its beat, and is ready, only at count 0, as a bank's at ρ = 0.
  *
  * A held seed (`seedParts` P > 0): the wrapper keeps the seed's beat in a register, filled a part a pop, and the
  * datapath takes it on every job's first firing. The unit loads it at the first beat (d = 0) of every SEED_JOBS-th job
  * from the run's start: there it pops the P parts (`pop` and `part`, the seed's ready), one a cycle while the seed's
  * reader has a beat and the unit has results left, busy whether or not the unit is frozen, then fires in a later
  * cycle; its other jobs fire with no pop. Its load state is three registers: `<unit>_seed_jobs_counter`, its jobs mod
  * SEED_JOBS (stepped on its giving firing, wrapping when + 1 reaches SEED_JOBS, so a SEED_JOBS of 0 is 1),
  * `<unit>_seed_loaded`, the load at that counter's 0 in (set by the last part's pop, cleared by the giving firing),
  * and `<unit>_seed_part`, the part to pop (at P > 1): SnaxGroupRule's seed_loads ≤ job / SEED_JOBS is a load wanted at
  * counter 0 and not loaded.
  *
  * A held seed loaded ahead (`seedAhead`): the wrapper's second register takes the next load's parts, popped one a
  * cycle while it is free (`<unit>_seed_next_full` low, or its load swapped in this cycle), the reader has a beat and
  * the run has jobs no load covers yet (`<unit>_seed_jobs_left`, the unit's jobs at the start, JOBS times the T of
  * every unit after it, less SEED_JOBS a load, never below 0). A job at counter 0 waits until the next register is
  * whole, then its first firing swaps it in (`swap`, the datapath's seed that register in that cycle), so only the
  * run's first load costs its parts before a firing.
  *
  * A drained output (`drainParts`, a sink without a bank): its result goes into the wrapper's register on the push and
  * leaves in the run's P parts (`io.settings.drain`), one a cycle while the writer is ready (`send`, `dpart`), from the
  * cycle after; `<unit>_drain_left` the parts still in it. The unit has room only when it is empty or its last part
  * leaves in the cycle; a part held for the writer is stall_out, a part sent busy, and the run ends when the last
  * result's last part leaves.
  *
  * A held link into a bank is the same: its buffer's beat is needed and popped only at ρ = 0 (`take`, for the wrapper's
  * hold register), so a result of its producer feeds ROWS of the bank's firings and the producer's digit for the bank
  * steps by ROWS, wrapping at its T. A fork link gives the fork's beat to a unit down the chain through a ring of D
  * beats (`<head>_<to>_fork_occupancy`, `_wslot`, `_rslot`): loaded when the fork's units fire, popped by its
  * consumer's firing, which needs occupancy > 0; the fork is held, as when split, while the ring is full and its
  * consumer does not pop.
  *
  * A halo on unit k loads its `HaloLink` N + H times a run, N the unit's firings: load i fires the unit when i ≥ H and
  * pops the source (the first tap's reader or link) when i < N, else `zero` gives the link zeros (the flush). Its fill
  * loads (`<unit>_halo_fill`, to H) need the source's beat and no room, and do not fire the unit; a firing load is the
  * firing, which needs the source's beat only while it has beats left. Whether it has is a count of the source's pops
  * in the unit's own digits (`<unit>_halo_..._counter`, its jobs digit at JOBS: none left), never against N. A link
  * source is popped by the load, so its producer counts its own results (it never borrows its consumer's test).
  */
class GroupRule(val desc: GroupDesc, jobWidth: Int = 32) {
  // NB (D153): a unit counts its results in nested counters, never against n_k; snax-gvsoc's SnaxGroupRule must
  // count the same.
  // The C++ stays the spec (it counts firings up to n_k); here a register exists only for what a firing changes, and
  // a unit counts its results in nested counters, never against a product. No copy of a setting: JOBS
  // and each open T are the csr's CSRs, read live as `io.settings`, which `<tag>_csr` holds constant through the run
  // (it holds a write to them while the group is busy); a fixed T (`params.T`, `UnitDesc.fixedT`) is a constant.
  //   - A unit with T != 1 keeps its beat counter d (`<unit>_job_beats_counter`, its firings mod T): `first` is d = 0,
  //     and a firing is its job's last, giving a result, at d + 1 = T for a T from the csr (the + 1 shared with the
  //     counter's increment) or d = T − 1 for a fixed T (a constant test).
  //   - The results it has given, g_k, are tested only for g_k != R_k (it wants to fire while it has results left):
  //     - A unit at L 0 whose out-link is a wire keeps no count and borrows its consumer s's test: its giving firing
  //       is s's firing, so g_k = T_s · g_s + d_s, and g_k != R_k exactly when g_s != R_s. A wire chain at L 0 so
  //       ends at the segment's last unit.
  //     - Any other unit (the sink, one feeding a buffer, one at L >= 1) counts its giving firings in mixed radix: a
  //       digit per unit after it with T != 1 (`<unit>_<downstream>_job_beats_counter`, nearest first, each wrapping
  //       at that unit's T as d does), then a jobs digit g (`<unit>_jobs_counter`), left = (g != JOBS). R_k = JOBS ·
  //       ∏ T over those units, so g_k = R_k exactly when its jobs digit is JOBS.
  //   - No count of the sink's pushes: with L its latency, g its jobs digit and v its pipeline's valid bits, done is
  //     its push with
  //       g + 1 = JOBS (L = 0: the push is the giving firing, in the cycle g counts it; the + 1 shared with g's)
  //       g = JOBS ∧ ¬(v(i) for some i < L − 1) (L ≥ 1: g already counts the result given, the pipeline below the head
  //       is empty; the test is ¬left)
  //   - The II gap: a register only at II > 1 (at II 1 it never leaves 0).
  // Kept: those counters, the pipeline, the lane, the buffers' occupancy and slots. Every counter is job_width bits,
  // a digit of a fixed T ⌈log₂ T⌉; LOWER refuses JOBS or a JOB_BEATS above 2^job_width − 1, so d and g stay at
  // most 2^job_width − 2 and d + 1, g + 1 fit.
  private val n       = desc.units.size
  private val descs   = desc.units
  private val links   = desc.links
  private val owner   = desc.output
  private val outputs = desc.outputs
  private val forked  = desc.forks.nonEmpty

  val io = Wire(new Bundle {
    val config    = Input(Bool())
    val settings  = Input(desc.settings(jobWidth))
    val in        = MixedVec(descs.map(u => Vec(u.inputs, new Handshake)))
    val out       = Flipped(new Handshake)
    val rest      = Option.when(outputs.size > 1)(Flipped(Vec(outputs.size - 1, new Handshake)))
    val units     = MixedVec(descs.indices.map(k => desc.enables(k)))
    val links     = MixedVec(desc.buffers.map(i => new LinkEnables(desc.links(i).depth)))
    val forkLinks = Option.when(desc.forkLinks.nonEmpty)(MixedVec(desc.forkLinks.map(f => new LinkEnables(f.depth))))
    val halos     = Option.when(desc.halos.nonEmpty)(Vec(desc.halos.size, new HaloEnables))
    val busy      = Output(Bool())
    val done      = Output(Bool())
    val last      = Output(Bool())
    val lasts     = Option.when(outputs.size > 1)(Output(Vec(outputs.size - 1, Bool())))
    val cls       = Output(UInt(2.W))
  })

  /** Output o's handshake (its sink's, `outputs(o)`). */
  private def outPort(o: Int): Handshake = if (o == 0) io.out else io.rest.get(o - 1)

  // The group's state: busy. Each chain's JOBS and each open unit's T are the csr's, live (SnaxGroupRule's jobs and
  // job_beats)
  private val busy = RegInit(false.B)
  private val jobs = io.settings.jobs
  private val open = descs.indices.filter(descs(_).fixedT.isEmpty)

  /** The JOBS of unit k's chain. */
  private def jobsOf(k: Int): UInt = if (desc.chain(k) == 0) jobs else io.settings.more.get(desc.chain(k) - 1)

  /** Unit k's T from the csr, its JOB_BEATS read live; None for a fixed T. */
  private def live(k: Int): Option[UInt] = Some(open.indexOf(k)).filter(_ >= 0).map(io.settings.beats(_))

  /** A bank's ROWS and a carried seed's CARRY, the csr's, live. */
  private def rowsOf(k:     Int): UInt = io.settings.rows.get(desc.banks.indexOf(k))
  private def carryOf(k:    Int): UInt = io.settings.carry.get(desc.carried.indexOf(k))
  private def holdOf(k:     Int): UInt = io.settings.hold.get(desc.holders.indexOf(k))
  private def seedJobsOf(k: Int): UInt = io.settings.seedJobs.get(desc.heldSeeds.indexOf(k))
  private def drainOf(k:    Int): UInt = io.settings.drain.get(desc.drained.indexOf(k))

  /** Unit k's T: its JOB_BEATS, or its fixed T. */
  private def tOf(k: Int): UInt = live(k).getOrElse(descs(k).fixedT.get.U)

  /** Whether `c`, a count of unit k's T with `inc` = c + 1, is at its last value: inc = T for a T from the csr, c = T −
    * 1 for a fixed T.
    */
  private def last(k: Int, c: UInt, inc: UInt): Bool =
    live(k).map(inc === _).getOrElse(c === (descs(k).fixedT.get - 1).U)
  private def succ(k: Int): Option[Int] = desc.outs(k).headOption.map(links(_).to)

  /** Whether unit j is fed by a held link. */
  private def heldInto(j: Int): Boolean = desc.holding(j)

  /** The units after k, nearest first. */
  private def after(k: Int): Seq[Int] = succ(k).map(s => s +: after(s)).getOrElse(Nil)

  /** Whether k borrows its consumer's test: at L 0 with a wire out, not into a halo (whose load, not its unit's firing,
    * takes k's result).
    */
  private def borrows(k: Int): Boolean =
    descs(k).latency == 0 && desc.outs(k).exists(links(_).depth == 0) && !desc.outs(k).exists(desc.haloEdge)

  /** A counter of a T: ⌈log₂ T⌉ bits for a fixed T, job_width for one from a JOB_BEATS. */
  private def counter(t: Option[Int], name: String): UInt =
    RegInit(0.U(t.map(log2Ceil(_)).getOrElse(jobWidth).W)).suggestName(name)

  // Per unit (SnaxGroupRule's UnitState): its job_beats_counter d (none at T 1); a counting unit's digits (per unit
  // after it with T != 1, then its jobs digit g); the II gap (has_fired and last_fire; none at II 1), the pipeline
  // (slots, v(L-1) the head), the lane
  private class UnitState(val k: Int) {
    val u          = descs(k)
    val d          = u.fixedT match {
      case Some(1) => 0.U(1.W)
      case t       => counter(t, s"${u.name}_job_beats_counter")
    }
    val digits     =
      if (borrows(k)) Nil
      else
        after(k).filter(descs(_).fixedT != Some(1)).map { j =>
          j -> counter(descs(j).fixedT, s"${u.name}_${descs(j).name}_job_beats_counter")
        }
    val dInc       = d + 1.U
    val g          = if (borrows(k)) None else Some(RegInit(0.U(jobWidth.W)).suggestName(s"${u.name}_jobs_counter"))
    val gInc       = g.map(_ + 1.U)
    val gap        = if (u.ii == 1) 0.U(1.W) else RegInit(0.U(log2Ceil(u.ii + 1).W)).suggestName(s"${u.name}_gap")
    val v          = RegInit(VecInit(Seq.fill(u.latency max 1)(false.B))).suggestName(s"${u.name}_v")
    val lane       = RegInit(0.U(log2Ceil(u.span).W)).suggestName(s"${u.name}_lane")
    // A bank's row, the beat mod ROWS, the only register a bank adds to the control
    val row        = Option.when(u.rows > 1)(RegInit(0.U(log2Ceil(u.rows).W)).suggestName(s"${u.name}_row"))
    // NB (D227): without a bank, its firings mod HOLD_BEATS, a counter of its own
    val held       = Option.when(u.holdBeats)(RegInit(0.U(jobWidth.W)).suggestName(s"${u.name}_hold_count"))
    // NB (D226): a held seed's load state: its jobs mod SEED_JOBS, the load at 0 in, the part to pop
    val seedJob    = Option.when(u.seedParts > 0)(RegInit(0.U(jobWidth.W)).suggestName(s"${u.name}_seed_jobs_counter"))
    val seedLoaded =
      Option.when(u.seedParts > 0 && !u.seedAhead)(RegInit(false.B).suggestName(s"${u.name}_seed_loaded"))
    val seedPart   =
      Option.when(u.seedParts > 1)(RegInit(0.U(log2Ceil(u.seedParts).W)).suggestName(s"${u.name}_seed_part"))
    // NB (D236): ahead, the next load's register whole and not swapped in, and the run's jobs no load covers yet
    val seedNext   = Option.when(u.seedAhead)(RegInit(false.B).suggestName(s"${u.name}_seed_next_full"))
    val seedLeft   = Option.when(u.seedAhead)(RegInit(0.U(jobWidth.W)).suggestName(s"${u.name}_seed_jobs_left"))
    // NB (D237): a drained output's parts still in its register
    val drainLeft  = Option.when(u.drainParts > 0)(
      RegInit(0.U(log2Ceil(u.drainParts + 1).W)).suggestName(s"${u.name}_drain_left")
    )
  }
  private val st = descs.indices.map(new UnitState(_))

  // Per halo: its fill count, and its source's pops counted in its unit's own digits (its d, a digit per later unit with
  // T != 1, a jobs digit), so the source has beats left while the jobs digit is not JOBS
  private class HaloState(val h: HaloDesc) {
    val k       = h.to
    val name    = descs(k).name
    val fill    = RegInit(0.U(log2Ceil(h.held + 1).W)).suggestName(s"${name}_halo_fill")
    val d       = descs(k).fixedT match {
      case Some(1) => 0.U(1.W)
      case t       => counter(t, s"${name}_halo_job_beats_counter")
    }
    val dInc    = d + 1.U
    val digits  = after(k).filter(descs(_).fixedT != Some(1)).map { j =>
      j -> counter(descs(j).fixedT, s"${name}_halo_${descs(j).name}_job_beats_counter")
    }
    val g       = RegInit(0.U(jobWidth.W)).suggestName(s"${name}_halo_jobs_counter")
    val left    = WireDefault(g =/= jobsOf(k)).suggestName(s"${name}_halo_left")
    val filling = WireDefault(fill =/= h.held.U).suggestName(s"${name}_halo_filling")
  }
  private val hs = desc.halos.map(new HaloState(_))

  /** Unit k's halo's state, if it has one; its outer input j's when that is the halo's source. */
  private def haloAt(k: Int): Option[HaloState] = hs.find(_.k == k)
  private def source(k: Int, j: Int): Option[HaloState] = haloAt(k).filter(_.h.input.contains(j))

  /** Outer input j of unit k's valid as the firing needs it: a halo's source only while it has beats left. */
  private def valid(k: Int, j: Int): Bool =
    source(k, j).map(x => io.in(k)(j).valid || !x.left).getOrElse(io.in(k)(j).valid)

  /** Unit k's `first`: its job's first beat (d = 0), a bank's each row's (d < ROWS). */
  private def first(k: Int): Bool = if (descs(k).rows > 1) st(k).d < rowsOf(k) else st(k).d === 0.U

  /** Whether outer input j of unit k is a held one at a row other than the first (a firing other than every H-th
    * without a bank): its beat neither needed nor taken.
    */
  private def heldOff(k: Int, j: Int): Bool =
    if (!descs(k).hold.contains(j)) false.B
    else if (descs(k).holdBeats) st(k).held.get =/= 0.U
    else st(k).row.get =/= 0.U

  /** Whether unit k has results left to give (g_k != R_k): its own jobs digit's, or its consumer's test. */
  private def left(k: Int): Bool = st(k).g.map(_ =/= jobsOf(k)).getOrElse(left(succ(k).get))

  // NB (D226): a held seed's load comes before the job it seeds: wanted at that job's first beat, never before (no
  // prefetch), its P pops one a cycle while the seed's reader has a beat, so a load adds P cycles; SNAX-GVSoC's
  // SnaxGroupRule must time it the same
  // NB (D236): ahead, the same job waits until the next load's register is whole
  private val loading = descs.indices.map { k =>
    val s = st(k)
    Option.when(descs(k).seedParts > 0)(
      WireDefault(s.d === 0.U && s.seedJob.get === 0.U && !s.seedLoaded.getOrElse(s.seedNext.get))
        .suggestName(s"${descs(k).name}_loading")
    )
  }

  // NB (D237): a drained output sends a part while its writer is ready; room for a push when its register is empty or
  // its last part leaves in the cycle; SNAX-GVSoC's SnaxGroupRule must time it the same
  private val send = descs.indices.map { k =>
    st(k).drainLeft.map(l =>
      WireDefault(l =/= 0.U && outPort(outputs.indexOf(k)).ready).suggestName(s"${descs(k).name}_drain_send")
    )
  }

  /** A sink's room at its outer output: its writer's ready, or a drained one's register. */
  private def outRoom(k: Int): Bool =
    st(k).drainLeft.map(l => l === 0.U || (l === 1.U && send(k).get)).getOrElse(outPort(outputs.indexOf(k)).ready)

  // Per buffer (SnaxGroupRule's LinkState): occupancy and the ring's write and read pointers, named after the link's
  // ends, `<from>_<to>_...` (a wire's are unused)
  private def link(i: Int, what: String) = s"${descs(links(i).from).name}_${descs(links(i).to).name}_$what"
  private val occupancy = links.zipWithIndex.map { case (e, i) =>
    RegInit(0.U(log2Ceil(e.depth + 1).W)).suggestName(link(i, "occupancy"))
  }
  private val wslot     = links.zipWithIndex.map { case (e, i) =>
    RegInit(0.U(log2Ceil(e.depth max 2).W)).suggestName(link(i, "wslot"))
  }
  private val rslot     = links.zipWithIndex.map { case (e, i) =>
    RegInit(0.U(log2Ceil(e.depth max 2).W)).suggestName(link(i, "rslot"))
  }

  // Per fork link the same, `<fork's first unit>_<to>_fork_...`
  private def forkHead(i: Int): Int = desc.forks(desc.forkLinks(i).fork).head
  private def forkLink(i: Int, what: String) =
    s"${descs(forkHead(i)).name}_${descs(desc.forkLinks(i).to).name}_fork_$what"
  private val forkOccupancy                  = desc.forkLinks.zipWithIndex.map { case (e, i) =>
    RegInit(0.U(log2Ceil(e.depth + 1).W)).suggestName(forkLink(i, "occupancy"))
  }
  private val forkWslot                      = desc.forkLinks.zipWithIndex.map { case (e, i) =>
    RegInit(0.U(log2Ceil(e.depth max 2).W)).suggestName(forkLink(i, "wslot"))
  }
  private val forkRslot                      = desc.forkLinks.zipWithIndex.map { case (e, i) =>
    RegInit(0.U(log2Ceil(e.depth max 2).W)).suggestName(forkLink(i, "rslot"))
  }

  /** One decision of the cycle (step()'s two passes), its wires named `<unit><tag>_<what>`; `held`, per unit whether it
    * is held from firing (a fork's), None for a group without a fork.
    */
  private class Pass(held: Option[Int => Bool], tag: String) {
    // step()'s forward pass, in topological order: what each unit offers whatever its room
    val inputs, avail, wants, wouldFire, gives, head, offer = Array.fill(n)(WireDefault(false.B))
    val fills                                               = Array.fill(hs.size)(WireDefault(false.B))
    hs.zip(fills).foreach { case (x, f) => f.suggestName(s"${x.name}${tag}_halo_fill_load") }

    /** In-edge i's beat: a wire's producer's offer, a buffer's occupancy (a held link's beat kept off its row's first).
      */
    def beat(i: Int): Bool =
      if (links(i).depth == 0) offer(links(i).from)
      else if (links(i).hold) occupancy(i) =/= 0.U || st(links(i).to).row.get =/= 0.U
      else occupancy(i) =/= 0.U
    for (k <- desc.order) {
      val u = descs(k)
      val s = st(k)
      inputs(k) := (if (u.hold.nonEmpty && !u.seeded) // NB (D190): a held input's beat only on a row's first firing
                      io.in(k).zipWithIndex.map { case (p, j) => p.valid || heldOff(k, j) }.reduce(_ && _)
                    else if (!u.seeded) io.in(k).indices.map(valid(k, _)).foldLeft(true.B)(_ && _)
                    else if (u.rows == 1 && u.seedParts > 0) // NB (D226): a held seed's job waits for its load
                      io.in(k).indices.init.map(valid(k, _)).foldLeft(true.B)(_ && _) && !loading(k).get
                    else if (u.rows == 1) // the seed only on the job's first beat
                      io.in(k).indices.init.map(valid(k, _)).foldLeft(true.B)(_ && _) &&
                      (s.d =/= 0.U || io.in(k).last.valid)
                    else                  // NB (D194): a seeded bank's seed on each of its job's first ROWS beats
                      io.in(k)
                        .init
                        .zipWithIndex
                        .map { case (p, j) => p.valid || heldOff(k, j) }
                        .foldLeft(true.B)(_ && _)                                     &&
                      (!first(k) || io.in(k).last.valid))
      // NB (D197): a held link's beat is needed only on a row's first firing; a fork link's while its ring holds one
      avail(k)  := desc
        .forkIns(k)
        .foldLeft(desc.ins(k).foldLeft(inputs(k)) { (a, i) =>
          a && (if (desc.haloEdge(i)) beat(i) || !haloAt(k).get.left // NB (D211): none needed in the flush
                else beat(i))
        })((a, i) => a && forkOccupancy(i) =/= 0.U)
      def want = held.fold(busy && left(k) && s.gap === 0.U)(h => busy && left(k) && s.gap === 0.U && !h(k))
      wants(k) := haloAt(k).fold(want)(x => want && !x.filling) // a filling halo's unit does not fire
      // NB (D211): a fill load takes the source's beat (none once it has no beats left) and needs no room
      for (x <- haloAt(k)) {
        val there = x.h.input.map(io.in(k)(_).valid).getOrElse(beat(desc.ins(k).head))
        fills(hs.indexOf(x)) := busy && x.filling && (there || !x.left)
      }
      wouldFire(k) := wants(k) && avail(k) && (if (u.span == 1) true.B else s.lane === (u.span - 1).U)
      gives(k) := wouldFire(k) && (if (u.rows > 1) (s.d +& rowsOf(k)) >= tOf(k) else last(k, s.d, s.dInc))
      head(k)  := (if (u.latency > 0) s.v(u.latency - 1) else false.B)
      offer(k) := (if (u.latency > 0) head(k) else gives(k))
      Seq(avail(k) -> "avail", wants(k) -> "wants", gives(k) -> "gives", offer(k) -> "offer").foreach { case (b, w) =>
        b.suggestName(s"${u.name}${tag}_$w")
      }
    }

    // step()'s backward pass, in reverse order: room, frozen, fire, read, give (the C++'s push); an out-edge takes on
    // its consumer's firing
    val room, frozen, fire, read, give = Array.fill(n)(WireDefault(false.B))

    /** Whether unit k takes its held link's beat: it fires at row 0. */
    def taken(k: Int): Bool = fire(k) && st(k).row.get === 0.U

    /** Halo x's load (a fill load or its unit's firing) and its source's pop (a load while the source has beats left).
      */
    def load(x: Int): Bool = fills(x) || fire(hs(x).k)
    def pop(x:  Int): Bool = load(x) && hs(x).left

    /** Link i's beat taken: its consumer's firing, a held link's take, a halo's pop. */
    def consumed(i: Int): Bool = {
      val e = links(i)
      if (e.hold) taken(e.to) else if (desc.haloEdge(i)) pop(hs.indexWhere(_.k == e.to)) else fire(e.to)
    }
    for (k <- desc.order.reverse) {
      val u    = descs(k)
      val take = desc.outs(k).map { i =>
        val e = links(i)
        if (e.depth == 0) consumed(i) else occupancy(i) < e.depth.U || consumed(i)
      }
      room(k) := take.foldLeft(if (outputs.contains(k)) outRoom(k) else true.B)(_ && _)
      frozen(k) := (if (u.latency > 0) head(k) else gives(k)) && !room(k)
      fire(k)   := wouldFire(k)                               && !frozen(k)
      give(k)   := (if (u.latency > 0) head(k) else gives(k)) && !frozen(k)
      read(k)   := wants(k)                                   && avail(k) && !frozen(k)
      Seq(frozen(k) -> "frozen", fire(k) -> "fire", give(k) -> "give", read(k) -> "read").foreach { case (b, w) =>
        b.suggestName(s"${u.name}${tag}_$w")
      }
    }
  }

  // NB (D189): a forked input's units fire together. The free pass decides the cycle with no unit held; a fork's unit
  // that fires there is held when any fork's unit cannot (the chains are all joined by forks), and the cycle is
  // decided again: SnaxGroupRule's step(), which blocks such units until no fork is split
  private val members                                  = desc.forks.flatten.distinct.sorted
  private val held                                     = Option.when(forked) {
    val free  = new Pass(None, "_free")
    val all   = WireDefault(members.map(free.fire(_)).reduce(_ && _)).suggestName("forks_fire")
    // NB (D196): a fork with a buffered branch takes its beat only when the buffer has room: below its depth, or its
    // consumer pops one in the cycle
    val stuck = desc.forkLinks.zipWithIndex.map { case (e, i) => forkOccupancy(i) === e.depth.U && !free.fire(e.to) }
    val split = if (stuck.isEmpty) !all else WireDefault(!all || stuck.reduce(_ || _)).suggestName("forks_held")
    (k: Int) => if (members.contains(k)) free.fire(k) && split else false.B
  }
  private val pass                                     = new Pass(held, "")
  private val (inputs, avail, wants, wouldFire, gives) =
    (pass.inputs, pass.avail, pass.wants, pass.wouldFire, pass.gives)
  private val (head, frozen, fire, read, give)         = (pass.head, pass.frozen, pass.fire, pass.read, pass.give)

  // NB (D236): ahead, a load's first job's first firing swaps it in; the next load's pops start when the register is
  // free (in that swap's cycle too) and the run has jobs no load covers. NB (D226): else a load is popped before its
  // job, from its first beat, while the unit has results left
  private val swap    = descs.indices.map { k =>
    Option.when(descs(k).seedAhead)(
      WireDefault(fire(k) && st(k).d === 0.U && st(k).seedJob.get === 0.U).suggestName(s"${descs(k).name}_seed_swap")
    )
  }
  private val seedPop = descs.indices.map { k =>
    val s = st(k)
    loading(k).map { l =>
      val want =
        if (descs(k).seedAhead) s.seedLeft.get =/= 0.U && (!s.seedNext.get || swap(k).get) else l && left(k)
      WireDefault(busy && want && io.in(k).last.valid).suggestName(s"${descs(k).name}_seed_pop")
    }
  }

  // The outer ports: input j's ready is its unit's firing (a seed's that firing on its job's first beat); the
  // output's valid its owner's offer
  for {
    k      <- 0 until n
    (p, j) <- io.in(k).zipWithIndex
  } p.ready := (if (source(k, j).nonEmpty) pass.pop(hs.indexOf(source(k, j).get)) // NB (D211): the halo's pop
                else if (descs(k).seeded && j == descs(k).inputs - 1 && descs(k).seedParts > 0) seedPop(k).get
                else if (descs(k).seeded && j == descs(k).inputs - 1 && descs(k).rows > 1) fire(k) && first(k)
                else if (descs(k).seeded && j == descs(k).inputs - 1) fire(k) && st(k).d === 0.U
                else if (descs(k).hold.contains(j)) fire(k) && !heldOff(k, j)
                else fire(k))
  for ((k, o) <- outputs.zipWithIndex)
    outPort(o).valid := st(k).drainLeft.map(_ =/= 0.U).getOrElse(pass.offer(k)) // a drained one's: a part in it

  // The datapaths' enables and the buffers'
  for (k <- 0 until n) {
    val e = io.units(k)
    e.fire  := fire(k)
    e.first := first(k)
    e.read  := read(k)
    e.lane  := st(k).lane
    e.adv   := !frozen(k)
    e.give  := give(k)
    for {
      r    <- e.row
      d    <- e.drain
      x    <- st(k).row
    } {
      r := x
      d := WireDefault(Mux(x === 0.U, rowsOf(k) - 1.U, x - 1.U)).suggestName(s"${descs(k).name}_drain")
    }
    // NB (D192): the carried seed's value is the datapath's only from the CARRY-th job on, its jobs counter
    for (u <- e.useSeed) u := WireDefault(st(k).g.get >= carryOf(k)).suggestName(s"${descs(k).name}_use_seed")
    for (t <- e.take) t    := WireDefault(pass.taken(k)).suggestName(s"${descs(k).name}_take")
    for (p <- e.pop) p     := seedPop(k).get
    for (p <- e.part) p    := st(k).seedPart.getOrElse(0.U)
    for (w <- e.swap) w    := swap(k).get
    for (w <- e.send) w    := send(k).get
    for (w <- e.dpart) {
      val part = WireDefault(drainOf(k) - st(k).drainLeft.get).suggestName(s"${descs(k).name}_drain_part")
      w := part(w.getWidth - 1, 0)
    }
  }

  /** A buffer's take: its consumer's firing, a held link's on a row's first, a halo's pop. */
  private def pop(i: Int): Bool = pass.consumed(i)
  for ((i, b) <- desc.buffers.zipWithIndex) {
    val e = io.links(b)
    val l = links(i)
    e.load      := give(l.from)
    e.wslot     := (if (l.depth > 1) wslot(i) else 0.U)
    e.rslot     := (if (l.depth > 1) rslot(i) else 0.U)
    e.occupancy := occupancy(i) + give(l.from) - pop(i)
  }
  // A halo's: its load and, in the flush, zeros in its source's place
  for {
    ports     <- io.halos
    x         <- hs.indices
  } {
    ports(x).load := pass.load(x)
    ports(x).zero := pass.load(x) && !hs(x).left
  }
  // A fork link's: a load each beat its fork takes (its first unit fires), a take its consumer's firing
  for {
    ports     <- io.forkLinks
    (f, i)    <- desc.forkLinks.zipWithIndex
  } {
    val e = ports(i)
    e.load      := fire(forkHead(i))
    e.wslot     := (if (f.depth > 1) forkWslot(i) else 0.U)
    e.rslot     := (if (f.depth > 1) forkRslot(i) else 0.U)
    e.occupancy := forkOccupancy(i) + fire(forkHead(i)) - fire(f.to)
  }

  // The class, judged at the sinks (step()'s busy and waits, then its cls)
  // NB (D211): a fill load is busy; a fill waiting on its reader (its source with beats left) is stall_in
  // NB (D226): a held seed's pop is busy, frozen or not; NB (D237): a drained part sent busy, one held stall_out
  private val isBusy    = ((0 until n).map(k => !frozen(k) && (fire(k) || read(k) || st(k).gap =/= 0.U)) ++
    pass.fills ++ seedPop.flatten ++ send.flatten).reduce(_ || _)
  private val drainHeld = outputs.flatMap(k => st(k).drainLeft.map(_ =/= 0.U && !outPort(outputs.indexOf(k)).ready))
  private val waits     = ((0 until n).map(k => !frozen(k) && wants(k) && !inputs(k)) ++
    hs.collect { case x if x.h.input.nonEmpty => busy && x.filling && x.left && !io.in(x.k)(x.h.input.get).valid })
    .reduce(_ || _)
  io.cls := Mux((outputs.map(frozen(_)) ++ drainHeld).reduce(_ || _), 2.U, Mux(isBusy, 0.U, Mux(waits, 1.U, 3.U)))

  // The sink's R-th push ends the run (the done formula above): then every unit has fired its n, nothing is in flight
  // and every buffer is empty, SnaxGroupRule's finished()
  // NB (D174): lastResult is done's formula without give(owner), registers and the csr's JOBS only, never the push:
  // the packer's room, which the sink's frozen reads, must not depend on itself (snax-gvsoc's SnaxPacker: pushes =
  // results - 1)
  private def lastOf(k: Int): Bool = {
    val sinkL = descs(k).latency
    busy                                                         &&
    (if (sinkL == 0) st(k).gInc.get === jobsOf(k) else !left(k)) &&
    !(if (sinkL > 1) st(k).v.take(sinkL - 1).reduce(_ || _) else false.B)
  }
  private val lastResult = lastOf(owner)

  /** Whether sink k has given its last result and holds none (its jobs digit at its JOBS, its pipeline empty). */
  private def ended(k: Int): Bool = !left(k) && !(if (descs(k).latency > 0) st(k).v.reduce(_ || _) else false.B)

  /** NB (D237): a drained sink ends when its last result's last part leaves, its register empty after the cycle. */
  private def drainedOut(k: Int): Bool = ended(k) && outRoom(k)
  // With several chains the run ends when every chain has: one ended in an earlier cycle has given its last
  // result and holds none, until the next start clears its counters
  private val done =
    if (outputs.size == 1)
      if (descs(owner).drainParts > 0) busy && drainedOut(owner) else lastResult && give(owner)
    else
      busy && outputs.map { k =>
        val lastNow = if (k == owner) lastResult else WireDefault(lastOf(k)).suggestName(s"${descs(k).name}_last")
        val now     = if (descs(k).drainParts > 0) drainedOut(k) else ended(k) || lastNow && give(k)
        WireDefault(now).suggestName(s"${descs(k).name}_done")
      }.reduce(_ && _)

  io.done := done
  io.busy := busy
  io.last := lastResult
  for {
    lasts  <- io.lasts
    (k, o) <- outputs.zipWithIndex.tail
  } lasts(o - 1) := lastOf(k)

  // The registers, as step() (the backward pass the pipeline, the II and the lane; then the buffers) and start() (the
  // II gap carries over) change them
  for (k      <- 0 until n) {
    val u = descs(k)
    val s = st(k)
    if (u.ii > 1) when(fire(k)) {
      s.gap := (u.ii - 1).U
    }.elsewhen(s.gap =/= 0.U) {
      s.gap := s.gap - 1.U
    }
    if (u.latency > 0) when(!frozen(k)) {
      for (i <- u.latency - 1 until 0 by -1) s.v(i) := s.v(i - 1)
      s.v(0) := fire(k) && gives(k)
    }
    if (u.span > 1) when(fire(k)) {
      s.lane := 0.U
    }.elsewhen(read(k)) {
      s.lane := s.lane + 1.U
    }
  }
  for (i      <- desc.buffers) {
    val Link(from, _, _, d, _) = links(i)
    val take                   = pop(i)
    when(give(from)) { wslot(i) := (if (d > 1) Mux(wslot(i) === (d - 1).U, 0.U, wslot(i) + 1.U) else 0.U) }
    when(take) { rslot(i) := (if (d > 1) Mux(rslot(i) === (d - 1).U, 0.U, rslot(i) + 1.U) else 0.U) }
    occupancy(i) := occupancy(i) + give(from) - take
  }
  for ((f, i) <- desc.forkLinks.zipWithIndex) {
    val (load, take, d) = (fire(forkHead(i)), fire(f.to), f.depth)
    when(load) { forkWslot(i) := (if (d > 1) Mux(forkWslot(i) === (d - 1).U, 0.U, forkWslot(i) + 1.U) else 0.U) }
    when(take) { forkRslot(i) := (if (d > 1) Mux(forkRslot(i) === (d - 1).U, 0.U, forkRslot(i) + 1.U) else 0.U) }
    forkOccupancy(i) := forkOccupancy(i) + load - take
  }

  when(io.config) {
    busy := true.B
    for (s <- st) {
      if (s.u.fixedT != Some(1)) s.d := 0.U
      s.digits.foreach(_._2 := 0.U)
      s.g.foreach(_ := 0.U)
      s.lane                         := 0.U
      s.row.foreach(_ := 0.U)
      s.held.foreach(_ := 0.U)
      s.seedJob.foreach(_ := 0.U)
      s.seedLoaded.foreach(_ := false.B)
      s.seedPart.foreach(_ := 0.U)
      s.seedNext.foreach(_ := false.B)
      // NB (D236): the unit's jobs this run, JOBS times the T of every unit after it
      for (x <- s.seedLeft)
        x                            := after(s.k)
          .filter(descs(_).fixedT != Some(1))
          .foldLeft(jobsOf(s.k))((a, j) => (a * tOf(j))(jobWidth - 1, 0))
      s.drainLeft.foreach(_ := 0.U)
    }
    for (x <- hs) {
      x.fill                                := 0.U
      if (descs(x.k).fixedT != Some(1)) x.d := 0.U
      x.digits.foreach(_._2 := 0.U)
      x.g                                   := 0.U
    }
  }.otherwise {
    // A halo's fill loads count to H; its source's pops step its digits as its unit's firings step the unit's
    for ((x, i) <- hs.zipWithIndex) {
      when(pass.fills(i)) { x.fill := x.fill + 1.U }
      when(pass.pop(i)) {
        val wrap = if (descs(x.k).fixedT == Some(1)) true.B else last(x.k, x.d, x.dInc)
        if (descs(x.k).fixedT != Some(1)) x.d := Mux(wrap, 0.U, x.dInc)
        val carry = x.digits.foldLeft(wrap) { case (in, (j, digit)) =>
          val inc = if (heldInto(j)) digit +& rowsOf(j) else digit + 1.U
          val end = if (heldInto(j)) inc === tOf(j) else last(j, digit, inc)
          when(in) { digit := Mux(end, 0.U, inc) }
          in && end
        }
        when(carry) { x.g := x.g + 1.U }
      }
    }
    for (k      <- 0 until n) when(fire(k)) {
      val s = st(k)
      if (descs(k).rows > 1) { // NB (D191): a bank gives on its job's last ROWS firings and counts its jobs
        val wrap = last(k, s.d, s.dInc)
        s.d := Mux(wrap, 0.U, s.dInc)
        for {
          g    <- s.g
          inc  <- s.gInc
        } when(wrap) { g := inc }
        for (r <- s.row) r := Mux(r +& 1.U === rowsOf(k), 0.U, r + 1.U)
      } else {
        for (h <- s.held) h := Mux(h +& 1.U === holdOf(k), 0.U, h + 1.U)
        if (descs(k).fixedT != Some(1)) s.d := Mux(gives(k), 0.U, s.dInc)
        // a held seed's job done: the next job's load is wanted when its jobs counter wraps
        for (j <- s.seedJob) when(gives(k)) { j := Mux(j +& 1.U >= seedJobsOf(k), 0.U, j + 1.U) }
        for (l <- s.seedLoaded) when(gives(k)) { l := false.B }
        // A giving firing counts in mixed radix: each digit wraps at its unit's T and carries into the next, the last
        // into the jobs digit
        when(gives(k)) {
          val carry = s.digits.foldLeft(true.B) { case (in, (j, digit)) =>
            // NB (D197): across a held link a result feeds a bank row's ROWS firings, so that digit steps by ROWS
            val inc  = if (heldInto(j)) digit +& rowsOf(j) else digit + 1.U
            val wrap = if (heldInto(j)) inc === tOf(j) else last(j, digit, inc)
            when(in) { digit := Mux(wrap, 0.U, inc) }
            in && wrap
          }
          for {
            g <- s.g
            inc <- s.gInc
          } when(carry) { g := inc }
        }
      }
    }
    // Ahead, a swap frees the next load's register (a load completed in the same cycle fills it again)
    for {
      (k, w)    <- descs.indices.zip(swap)
      sw        <- w
    } when(sw) { st(k).seedNext.get := false.B }
    // A held seed's pop: the part counter steps, the last part's pop marks the load in (ahead, into the next
    // register, its SEED_JOBS jobs covered)
    for {
      (k, p)    <- descs.indices.zip(seedPop)
      pop       <- p
    } when(pop) {
      val s    = st(k)
      val last = s.seedPart.map(_ === (descs(k).seedParts - 1).U).getOrElse(true.B)
      for (x <- s.seedPart) x := Mux(last, 0.U, x + 1.U)
      when(last) {
        s.seedLoaded.foreach(_ := true.B)
        s.seedNext.foreach(_ := true.B)
        for (x <- s.seedLeft) {
          val f = Mux(seedJobsOf(k) === 0.U, 1.U, seedJobsOf(k))
          x := Mux(x > f, x - f, 0.U)
        }
      }
    }
    // A drained output: a push fills its register with the run's parts, a part sent empties one
    for {
      k         <- 0 until n
      l         <- st(k).drainLeft
    }
      when(give(k)) { l := drainOf(k) }.elsewhen(send(k).get) { l := l - 1.U }
    when(done) { busy := false.B }
  }
}
