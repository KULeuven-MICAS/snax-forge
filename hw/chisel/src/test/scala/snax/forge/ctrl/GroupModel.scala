package snax.forge.ctrl

/** SnaxGroupRule as snax-gvsoc's `snax/snax_group.hpp` states it, in Scala: the golden model of `GroupCtrl`. Written
  * the C++ way, not the Chisel way: the units in Kahn's order over the links (its own, not `GroupDesc`'s), each unit
  * counting its firings up to n_k (its chain's JOBS · T for a sink, n_succ · T_k before it), a firing giving a result
  * when its index plus one is a multiple of T_k, results riding an L-slot pipeline that freezes when its head has no
  * room, the II counting from the cycle of the last firing, the class judged at the sinks, and the run ending when
  * every unit has fired its n, nothing is in flight and every buffer is empty.
  *
  * Several chains: each the units whose links lead to a sink, a tree (a unit fed by several links has a beat when each
  * offers one), the sinks in unit order the outputs, each with its JOBS and its room; `forks`, the units each forked
  * input feeds (heads). A forked input's units fire together: the cycle is decided with no unit blocked, then again
  * with every unit that fires blocked while another unit of its fork does not fire, until no fork is split
  * (snax-gvsoc's `snax/snax_group_rule.py`).
  *
  * Per cycle: `start(...)` first when a start is offered, then `step(inputs, rooms, seeds)`, which steps the rule only
  * in a busy cycle (None otherwise). A seeded unit (`UnitDesc.seeded`) takes `inputs(k)` for its other outer inputs and
  * `seeds(k)` for its seed: its job's first beat waits for the seed (fire = a.valid ∧ (¬first ∨ seed.valid)), and that
  * firing takes it (`UnitStep.seed`).
  *
  * A bank (`UnitDesc.rows` R > 1, a sink; its ROWS the start's, R by default): a firing's row is its firings mod ROWS,
  * `first` on a job's first ROWS firings, a result on each of its last ROWS. A held link (`Link.hold`) into it is
  * needed and taken (`UnitStep.take`) only at row 0, so its producer gives one result a ROWS firings. A fork link
  * (`forkLinks`) gives its fork's beat, when the fork's units fire, to a unit down the chain through a ring of D beats,
  * which that unit needs one of and pops on each firing; the fork is blocked, as a split one, while the ring is full
  * and its consumer does not pop (snax-gvsoc's `snax/snax_group_rule.py`). A bank's held outer inputs are not modelled.
  *
  * A unit without a bank that holds (`UnitDesc.holdBeats`; its HOLD_BEATS H the start's): its held outer inputs' valid
  * is `holds(k)` in `step`, needed only where its firings mod H = 0, and taken (`UnitStep.take`) there.
  *
  * A held seed (`UnitDesc.seedParts` P > 0; its SEED_JOBS F the start's): a register of the seed's beat, loaded in P
  * parts. At a job's first beat whose job (firings / T, from 0 each run) is a multiple of F, while its loads this run
  * are at most job / F, the unit pops a part a cycle while `seeds(k)` (its reader's valid) holds and it has firings
  * left (`UnitStep.pop`, `part` the part), busy whether or not it is frozen, and cannot fire; the P-th pop completes
  * the load, so the job fires in a later cycle. A part missing then is stall_in. `register(k)` is its parts as popped,
  * each the `seedData` given to `step` in that cycle.
  *
  * Loaded ahead (`UnitDesc.seedAhead`): its loads this run are ceil(jobs / F), its jobs its firings / T; the next
  * load's parts are popped into `next(k)` while it is free (its loads made equal its swaps, the swap of this cycle
  * counted), the reader has a beat and loads are left, from the start; a job at a multiple of F waits as above, and its
  * first firing swaps the next register in (`UnitStep.swap`, `register(k)` then the next's before this cycle's pop).
  *
  * A drained output (`UnitDesc.drainParts`; its parts P the start's `drains`, the most by default): a push loads its
  * register with P parts, sent one a cycle while the sink's room holds (`UnitStep.send`, `dpart` the part), from the
  * cycle after; the sink has room for a push only when none is left or its last leaves in the cycle, a part held for
  * the writer is stall_out, a part sent busy, and the run ends once every register is empty.
  *
  * A halo (`halos`) on unit k counts its loads up to N + H, N the unit's firings: load i fires the unit when i >= H and
  * pops the source (its outer input, whose valid is `haloIn`, or its in-edge) when i < N. A fill load (i < H) needs the
  * source's beat (none once i >= N) and no room; a firing load is the unit's firing, which needs the source only while
  * i < N. `Step.halos` gives each one's load, pop and zero (a load with i >= N).
  */
class GroupModel(
  val units:     Seq[UnitDesc],
  val links:     Seq[Link],
  val forks:     Seq[Seq[Int]] = Nil,
  val forkLinks: Seq[ForkLink] = Nil,
  val halos:     Seq[HaloDesc] = Nil
) {

  case class UnitStep(
    fire:   Boolean,
    result: Boolean,
    push:   Boolean,
    read:   Boolean,
    lane:   Int,
    first:  Boolean,
    frozen: Boolean,
    seed:   Boolean = false,
    take:   Boolean = false,
    pop:    Boolean = false,
    part:   Int     = 0,
    swap:   Boolean = false,
    send:   Boolean = false,
    dpart:  Int     = 0
  )
  case class LinkStep(load: Boolean, take: Boolean, wslot: Int, rslot: Int, occupancy: Int)
  case class HaloStep(load: Boolean, pop: Boolean, zero: Boolean)
  case class Step(
    units: Seq[UnitStep],
    links: Seq[LinkStep],
    cls:   Int,
    end:   Boolean,
    forks: Seq[LinkStep] = Nil,
    halos: Seq[HaloStep] = Nil
  )

  private val n    = units.size
  private val ins  = units.indices.map(k => links.indices.filter(links(_).to == k))
  private val outs = units.indices.map(k => links.indices.filter(links(_).from == k))
  private val order: Seq[Int] = {
    var left = units.indices.toList
    var out  = Vector.empty[Int]
    while (left.nonEmpty) {
      val k = left.find(k => ins(k).forall(i => out.contains(links(i).from))).get
      out :+= k; left = left.filterNot(_ == k)
    }
    out
  }

  /** The sinks in unit order, the outputs; per unit its chain's output. */
  val sinks: Seq[Int] = units.indices.filter(outs(_).isEmpty)
  private val chain = units.indices.map { k =>
    var x = k
    while (outs(x).nonEmpty) x = links(outs(x).head).to
    sinks.indexOf(x)
  }

  private class UnitState(l: Int) {
    var slots    = Array.fill(l)(false)
    var hasFired = false
    var lastFire = 0L
    var firings  = 0L
    var lane     = 0
    var loads    = 0L // a held seed's loads this run, and the parts of the next popped
    var part     = 0
    var swaps    = 0L // ahead: the loads swapped in, and the loads this run
    var total    = 0L
    var left     = 0  // a drained output's parts still in its register
  }
  private class LinkState         { var occupancy, wptr, rptr = 0 }

  private val u       = units.map(x => new UnitState(x.latency))
  private val l       = links.map(_ => new LinkState)
  private val fl      = forkLinks.map(_ => new LinkState)
  private val holding = units.indices.map(k => ins(k).exists(links(_).hold))
  private val hl      = Array.fill(halos.size)(0L) // each halo's loads this run

  /** Whether link i feeds a halo's first tap; halo x's unit's N, its source's beats. */
  private def haloEdge(i: Int): Boolean = halos.exists(h => h.input.isEmpty && ins(h.to) == Seq(i))
  private def nOf(x:      Int): Long    = counts(halos(x).to)
  private var rows     = units.map(_.rows.toLong)
  private var hold     = units.map(_ => 1L)
  private var seedJobs = units.map(_ => 1L)

  /** Each held seed's register, its parts as popped (part p at index p); ahead, the next load's. */
  val register: Seq[Array[BigInt]] = units.map(x => Array.fill(x.seedParts)(BigInt(0)))
  val next:     Seq[Array[BigInt]] = units.map(x => Array.fill(if (x.seedAhead) x.seedParts else 0)(BigInt(0)))
  private var drains = units.map(_.drainParts.toLong)

  /** Drained unit k's parts still in its register. */
  def left(k: Int): Int = u(k).left

  /** Whether held seed k wants its load: at a job's first beat with its loads at most job / SEED_JOBS. */
  private def loading(k: Int): Boolean = {
    val f = u(k).firings
    units(k).seedParts > 0 && f % beats(k) == 0 && u(k).loads <= f / beats(k) / (seedJobs(k) max 1L)
  }

  /** Unit k's firings a held beat is kept: its bank's ROWS, else its HOLD_BEATS, else 1. */
  private def period(k: Int): Long = if (units(k).rows > 1) rows(k) else if (units(k).holdBeats) hold(k) else 1L
  private var started = false
  private var startAt = 0L
  private var endAt   = -1L
  private var beats   = Seq.fill(n)(1L)
  private var counts  = Seq.fill(n)(0L)
  var cycle           = 0L
  var classes         = Array.fill(4)(0)

  def idle:        Boolean = !started || (endAt != -1 && endAt < cycle)
  def busy:        Boolean = started                  && cycle > startAt && (endAt == -1 || cycle <= endAt)
  def headFirings: Long    = u(order.head).firings

  /** Each unit's firings in a run of `jobs` (one per output), unit k a result every t(k) firings; across a held link
    * one result a bank row's ROWS firings.
    */
  def firings(jobs: Seq[Long], t: Seq[Long]): Seq[Long] = {
    val c = Array.fill(n)(0L)
    for (k <- order.reverse)
      c(k) = outs(k).headOption.map { i =>
        val e = links(i)
        c(e.to) / (if (e.hold) rows(e.to) else 1L)
      }.getOrElse(jobs(chain(k))) * t(k)
    c.toSeq
  }

  def start(jobs: Long, t: Seq[Long]): String = start(Seq.fill(sinks.size)(jobs), t)

  def start(jobs: Seq[Long], t: Seq[Long]): String = start(jobs, t, units.map(_.rows.toLong))

  /** A start with each bank's ROWS (1 for a unit without a bank), each HOLD_BEATS (1 for a unit without one) and each
    * SEED_JOBS (1 for a unit without a held seed).
    */
  def start(
    jobs:      Seq[Long],
    t:         Seq[Long],
    bankRows:  Seq[Long],
    holdBeats: Seq[Long] = Nil,
    seedJobs:  Seq[Long] = Nil,
    drainRun:  Seq[Long] = Nil
  ): String =
    if (!idle) "refused"
    else if (jobs.contains(0L) || t.contains(0L)) "ignored"
    else {
      started                  = true; startAt = cycle; endAt = -1; beats = t; rows = bankRows
      hold                     = if (holdBeats.isEmpty) units.map(_ => 1L) else holdBeats
      this.seedJobs            = if (seedJobs.isEmpty) units.map(_ => 1L) else seedJobs
      counts                   = firings(jobs, t)
      drains                   = if (drainRun.isEmpty) units.map(_.drainParts.toLong) else drainRun
      u.foreach { x => x.firings = 0; x.lane = 0; x.loads = 0; x.part = 0; x.swaps = 0; x.left = 0 }
      for (k <- units.indices if units(k).seedParts > 0) {
        val f = this.seedJobs(k) max 1L
        u(k).total = (counts(k) / t(k) + f - 1) / f
      }
      hl.indices.foreach(hl(_) = 0)
      classes                  = Array.fill(4)(0)
      "taken"
    }

  private def finished: Boolean =
    u.indices.forall(k => u(k).firings == counts(k) && !u(k).slots.contains(true) && u(k).left == 0) &&
      l.forall(_.occupancy == 0)                                                                     &&
      fl.forall(_.occupancy == 0) && halos.indices.forall(x => hl(x) == nOf(x) + halos(x).held)

  def step(inputs: Seq[Boolean], room: Boolean, seeds: Seq[Boolean]): Option[Step] =
    step(inputs, Seq.fill(sinks.size)(room), seeds)

  def step(inputs: Seq[Boolean], room: Boolean): Option[Step] = step(inputs, Seq.fill(sinks.size)(room), Nil)

  /** One decision of the cycle, changing no state, the units in `blocked` not firing: each unit's step, busy and waits.
    */
  private def decide(
    outer:   Seq[Boolean],
    rooms:   Seq[Boolean],
    blocked: Set[Int],
    haloIn:  Seq[Boolean]
  ): (Array[UnitStep], Boolean, Boolean, Array[Boolean]) = {
    val avail, wants, wouldFire, gives, head, offer = Array.fill(n)(false)
    val fills                                       = Array.fill(halos.size)(false)
    var fillWaits                                   = false
    def filling(x: Int) = hl(x) < halos(x).held
    def left(x:    Int) = hl(x) < nOf(x)
    for (k <- order) {
      val c            = units(k); val us = u(k)
      val taking       = us.firings                                                   % period(k) == 0
      val halo         = halos.indexWhere(_.to == k)
      def beat(i: Int) =
        if (links(i).depth == 0) offer(links(i).from) else l(i).occupancy > 0 || (links(i).hold && !taking)
      val linked       = ins(k).forall(i => beat(i) || (haloEdge(i) && !left(halo))) &&
        forkLinks.indices.filter(forkLinks(_).to == k).forall(fl(_).occupancy > 0)
      avail(k) = outer(k) && linked
      val iiOk = !us.hasFired || cycle >= us.lastFire + c.ii
      wants(k) = us.firings < counts(k) && iiOk && !blocked(k) && !(halo >= 0 && filling(halo))
      if (halo >= 0 && filling(halo)) { // a fill load: the source's beat (none once it has none left), no room
        val there = halos(halo).input.map(_ => haloIn(halo)).getOrElse(beat(ins(k).head))
        fills(halo) = there || !left(halo)
        fillWaits   = fillWaits || (halos(halo).input.nonEmpty && !fills(halo))
      }
      wouldFire(k) = wants(k) && avail(k) && (c.span == 1 || us.lane == c.span - 1)
      gives(k) = wouldFire(k)  && us.firings % beats(k) >= beats(k) - rows(k)
      head(k)  = c.latency > 0 && us.slots(c.latency - 1)
      offer(k) = if (c.latency > 0) head(k) else gives(k)
    }
    val st = Array.fill(n)(UnitStep(false, false, false, false, 0, false, false))
    var isBusy = fills.contains(true)
    var waits  = fillWaits
    for (k <- order.reverse) {
      val c        = units(k); val us = u(k)
      val writer   = if (sinks.contains(k)) rooms(sinks.indexOf(k)) else true
      // NB (D237): a drained sink sends a part while its writer has room, and pushes only into an empty register or
      // one whose last part leaves now
      val send     = c.drainParts > 0                           && us.left > 0 && writer
      val mine     = if (c.drainParts > 0) us.left == 0 || (us.left == 1 && send) else writer
      val unitRoom = mine                                       && outs(k).forall { i =>
        val to   = links(i).to
        val x    = halos.indexWhere(_.to == to)
        val take =
          if (links(i).hold) st(to).take
          else if (haloEdge(i)) (fills(x) || st(to).fire) && left(x) // the halo's pop
          else st(to).fire
        if (links(i).depth == 0) take else l(i).occupancy < links(i).depth || take
      }
      val frozen   = (if (c.latency > 0) head(k) else gives(k)) && !unitRoom
      val first    = us.firings                                  % beats(k) < rows(k)
      var s        = UnitStep(false, false, false, false, 0, first, frozen)
      if (!frozen) {
        s      = s.copy(
          fire   = wouldFire(k),
          result = gives(k),
          push   = if (c.latency > 0) head(k) else gives(k),
          read   = wants(k) && avail(k),
          lane   = us.lane
        )
        val inGap = us.hasFired && cycle < us.lastFire + c.ii
        isBusy = isBusy || s.fire || s.read || inGap
        waits  = waits || (wants(k) && !outer(k))
      }
      isBusy = isBusy || send
      st(k) = s.copy(
        seed  = s.fire && first && c.seeded,
        take  = s.fire && (holding(k) || c.holdBeats) && us.firings % period(k) == 0,
        swap  = c.seedAhead && s.fire && first && us.firings / beats(k) % (seedJobs(k) max 1L) == 0,
        send  = send,
        dpart = if (send) (drains(k) - us.left).toInt else 0
      )
    }
    (st, isBusy, waits, fills)
  }

  def step(inputs: Seq[Boolean], rooms: Seq[Boolean], seeds: Seq[Boolean]): Option[Step] =
    step(inputs, rooms, seeds, Seq.fill(halos.size)(true))

  /** A step with each halo's source valid (`haloIn`; any value for a link's), not in `inputs`. */
  def step(inputs: Seq[Boolean], rooms: Seq[Boolean], seeds: Seq[Boolean], haloIn: Seq[Boolean]): Option[Step] =
    step(inputs, rooms, seeds, haloIn, Nil)

  /** A step with each holding unit's held outer inputs' valid (`holds`, true where missing), not in `inputs`. */
  def step(
    inputs: Seq[Boolean],
    rooms:  Seq[Boolean],
    seeds:  Seq[Boolean],
    haloIn: Seq[Boolean],
    holds:  Seq[Boolean]
  ): Option[Step] = step(inputs, rooms, seeds, haloIn, holds, Nil)

  /** A step with each held seed's reader data (`seedData`, the part a pop takes), into `register`. */
  def step(
    inputs:   Seq[Boolean],
    rooms:    Seq[Boolean],
    seeds:    Seq[Boolean],
    haloIn:   Seq[Boolean],
    holds:    Seq[Boolean],
    seedData: Seq[BigInt]
  ): Option[Step] = {
    if (!busy) { cycle += 1; return None }
    val outer                      = units.indices.map { k =>
      val x      = halos.indexWhere(h => h.to == k && h.input.nonEmpty)
      val source = x < 0 || haloIn(x) || hl(x) >= nOf(x) // a halo's source only while it has beats left
      inputs(k)                                                                       && source   &&
      (!units(k).seeded || u(k).firings                                                % beats(k) >= rows(k) ||
        (if (units(k).seedParts > 0) !loading(k) else seeds.lift(k).getOrElse(true))) &&
      (!units(k).holdBeats || u(k).firings % period(k) != 0 || holds.lift(k).getOrElse(true))
    }
    // NB (D189): a forked input's units fire together; one that would fire waits while another cannot, and a fork with
    // a buffered branch while its ring is full and its consumer does not pop
    def split(st: Array[UnitStep]): Set[Int] =
      forks.flatMap(f => if (f.forall(st(_).fire)) Nil else f.filter(st(_).fire)).toSet ++
        forkLinks.indices.flatMap { i =>
          val f     = forks(forkLinks(i).fork)
          val stuck = fl(i).occupancy >= forkLinks(i).depth && !st(forkLinks(i).to).fire
          if (stuck && f.exists(st(_).fire)) f else Nil
        }
    var blocked                    = Set.empty[Int]
    var d                          = decide(outer, rooms, blocked, haloIn)
    var held                       = split(d._1)
    while (held.nonEmpty) {
      blocked ++= held
      d    = decide(outer, rooms, blocked, haloIn)
      held = split(d._1)
    }
    val (st0, busy0, waits, fills) = d
    val u0                         = u.map(_.left) // the drains' parts left before the cycle
    // a held seed's pop: its load wanted, firings left, its reader's beat there; ahead, the next register free (this
    // cycle's swap counted) and loads left
    val pops                       = units.indices.map { k =>
      val us = u(k)
      if (units(k).seedAhead)
        seeds.lift(k).getOrElse(true) && us.loads < us.total    && us.loads == us.swaps + (if (st0(k).swap) 1 else 0)
      else loading(k)                 && us.firings < counts(k) && seeds.lift(k).getOrElse(true)
    }
    val st                         = st0.zipWithIndex.map { case (s, k) =>
      if (pops(k)) s.copy(pop = true, part = u(k).part) else s
    }
    val isBusy                     = busy0 || pops.contains(true)
    val haloSteps                  = halos.indices.map { x =>
      val load = fills(x) || st(halos(x).to).fire
      HaloStep(load, load && hl(x) < nOf(x), load && hl(x) >= nOf(x))
    }
    for (k <- units.indices) {
      val c = units(k); val us = u(k); val s = st(k)
      if (!s.frozen) {
        for (i <- c.latency - 1 until 0 by -1) us.slots(i) = us.slots(i - 1)
        if (c.latency > 0) us.slots(0) = s.result
      }
      if (s.fire) { us.hasFired = true; us.lastFire = cycle; us.firings += 1; us.lane = 0 }
      else if (s.read) us.lane += 1
      if (s.swap) { us.swaps += 1; next(k).copyToArray(register(k)) }
      if (s.pop) {
        (if (c.seedAhead) next(k) else register(k)) (us.part) = seedData.lift(k).getOrElse(BigInt(0))
        us.part += 1
        if (us.part == c.seedParts) { us.part = 0; us.loads += 1 }
      }
      if (c.drainParts > 0) us.left = if (s.push) drains(k).toInt else us.left - (if (s.send) 1 else 0)
    }
    val linkSteps                  = links.indices.map { i =>
      val d = links(i).depth; val ls = l(i)
      if (d == 0) LinkStep(false, false, 0, 0, 0)
      else {
        val load = st(links(i).from).push
        val x    = halos.indexWhere(_.to == links(i).to)
        val take =
          if (links(i).hold) st(links(i).to).take else if (haloEdge(i)) haloSteps(x).pop else st(links(i).to).fire
        ring(ls, d, load, take)
      }
    }
    val forkSteps                  = forkLinks.indices.map { i =>
      ring(fl(i), forkLinks(i).depth, st(forks(forkLinks(i).fork).head).fire, st(forkLinks(i).to).fire)
    }
    for ((h, x) <- haloSteps.zipWithIndex if h.load) hl(x) += 1
    val drainHeld = sinks.exists(k => units(k).drainParts > 0 && u0(k) > 0 && !rooms(sinks.indexOf(k)))
    val cls       = if (sinks.exists(st(_).frozen) || drainHeld) 2 else if (isBusy) 0 else if (waits) 1 else 3
    classes(cls) += 1
    val end       = finished
    if (end) endAt = cycle
    cycle += 1
    Some(Step(st.toSeq, linkSteps, cls, end, forkSteps, haloSteps))
  }

  /** A buffer's cycle: its slots before the load and take, then its pointers and occupancy after. */
  private def ring(ls: LinkState, d: Int, load: Boolean, take: Boolean): LinkStep = {
    val r = LinkStep(load, take, ls.wptr, ls.rptr, 0)
    if (load) ls.wptr = (ls.wptr + 1) % d
    if (take) ls.rptr = (ls.rptr + 1) % d
    ls.occupancy += (if (load) 1 else 0) - (if (take) 1 else 0)
    r.copy(occupancy  = ls.occupancy)
  }
}
