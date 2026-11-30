package snax.forge.ctrl

import org.scalatest.flatspec.AnyFlatSpec

/** `GroupDesc` over edges: its topological order, head and owner, two chains on a fork with their outputs and chains,
  * gesummv's join (two links into one unit, a tree of one chain) with its firing counts, and the graphs it refuses with
  * SnaxGroupRule's reasons (a fork of links, two links into one input, a cycle, two chains no fork joins, a fork onto a
  * unit a link feeds or of one unit) or snax_group.cpp's (a link on an outer input, an input left to a link that none
  * feeds); atax's one group with its held link and fork link, and their refusals (a held link not a buffer into a bank,
  * a fork link of depth 0, into its own fork or onto a fed input).
  */
class GroupDescSpec extends AnyFlatSpec {

  private def unit(name: String, inputs: Int, linked: Seq[Int] = Nil) = UnitDesc(name, 1, 1, 1, inputs, Some(1), linked)

  behavior of "GroupDesc"

  it should "order a chain listed out of order, head first, and own the output at the sink" in {
    // u1 -> u2 -> u0
    val d = GroupDesc(
      "g",
      Seq(unit("u0", 0, Seq(0)), unit("u1", 2), unit("u2", 1, Seq(1))),
      Seq(Link(2, 0, 0, 0), Link(1, 2, 1, 1))
    )
    assert(d.order == Seq(1, 2, 0))
    assert(d.head == 1                       && d.output == 0)
    assert(d.ins == Seq(Seq(0), Nil, Seq(1)) && d.outs == Seq(Nil, Seq(1), Seq(0)))
    assert(d.buffers == Seq(1))
  }

  it should "give bicg's one pass two outputs, a chain each, joined by its fork" in {
    // mul -> sum, and mac; mul.a and mac.a forked
    val d =
      GroupDesc("g", Seq(unit("mul", 2), unit("sum", 0, Seq(0)), unit("mac", 2)), Seq(Link(0, 1, 0, 1)), Seq(Seq(0, 2)))
    assert(d.order == Seq(0, 2, 1) && d.head == 0)
    assert(d.outputs == Seq(1, 2)  && d.output == 1)
    assert(d.chain == Seq(0, 0, 1))
  }

  it should "give gesummv's join one chain, a tree into the axpby, its producers firing as its consumer counts" in {
    // mul -> sum and mul_1 -> sum_1, both sums into axpby's a and b; mul.b and mul_1.b forked (x)
    val units = Seq(
      unit("mul", 2),
      unit("sum", 0, Seq(0)),
      unit("mul_1", 2),
      unit("sum_1", 0, Seq(0)),
      unit("axpby", 0, Seq(0, 1))
    )
    val links = Seq(Link(0, 1, 0, 0), Link(2, 3, 0, 0), Link(1, 4, 0, 0), Link(3, 4, 1, 1))
    val d     = GroupDesc("g", units, links, Seq(Seq(0, 2)))
    assert(d.order == Seq(0, 2, 1, 3, 4) && d.head == 0)
    assert(d.outputs == Seq(4)           && d.output == 4       && d.chain == Seq(0, 0, 0, 0, 0))
    assert(d.ins(4) == Seq(2, 3)         && d.outs(1) == Seq(2) && d.outs(3) == Seq(3))
    // JOBS 3, each sum T 2: the axpby fires 3 times, each sum 3 times its T, each mul as its sum
    assert(new GroupModel(units, links, Seq(Seq(0, 2))).firings(Seq(3L), Seq(1L, 2L, 1L, 2L, 1L)) == Seq(6, 6, 6, 6, 3))
  }

  private def refused(
    units:     Seq[UnitDesc],
    links:     Seq[Link],
    why:       String,
    forks:     Seq[Seq[Int]] = Nil,
    forkLinks: Seq[ForkLink] = Nil
  ): Unit = {
    val e = intercept[IllegalArgumentException](GroupDesc("g", units, links, forks, forkLinks))
    assert(e.getMessage.contains(why), e.getMessage)
  }

  private val three = Seq(unit("a", 1), unit("b", 0, Seq(0)), unit("c", 0, Seq(0)))

  it should "refuse a fork of links, two links into one input, a cycle and two chains" in {
    refused(
      three,
      Seq(Link(0, 1, 0, 0), Link(0, 2, 0, 0)),
      "unit 0 has 2 out-edges (a fork of links): a unit gives its results to one link"
    )
    refused(
      Seq(unit("a", 1), unit("b", 1), unit("c", 0, Seq(0, 1))),
      Seq(Link(0, 2, 1, 0), Link(1, 2, 1, 1)),
      "unit 2: two links into its input 1; each input has one"
    )
    refused(
      Seq(unit("a", 1, Seq(1)), unit("b", 0, Seq(0))),
      Seq(Link(0, 1, 0, 0), Link(1, 0, 1, 0)),
      "the links form a cycle"
    )
    refused(
      Seq(unit("a", 1), unit("b", 0, Seq(0)), unit("c", 1), unit("d", 0, Seq(0))),
      Seq(Link(0, 1, 0, 0), Link(2, 3, 0, 0)),
      "the chains ending at b and d: no fork joins them; a group's chains share an input"
    )
  }

  it should "refuse a fork onto a unit a link feeds, of one unit or of a unit of span 2" in {
    val two  = Seq(unit("a", 1), unit("b", 1, Seq(1)), unit("c", 1))
    refused(two, Seq(Link(0, 1, 1, 0)), "fork: unit 1 is not a chain's head of span 1", Seq(Seq(2, 1)))
    refused(two, Seq(Link(0, 1, 1, 0)), "a fork gives one input to two or more units", Seq(Seq(0)))
    val wide = Seq(unit("a", 1), unit("b", 0, Seq(0)), UnitDesc("c", 1, 1, 2, 1, Some(1)))
    refused(wide, Seq(Link(0, 1, 0, 0)), "fork: unit 2 is not a chain's head of span 1", Seq(Seq(0, 2)))
  }

  it should "refuse a link to no unit or on an outer input, and an unfed input" in {
    refused(three, Seq(Link(0, 3, 0, 0)), "link 0: no such unit, or a depth below 0")
    refused(three, Seq(Link(0, 1, 0, -1)), "link 0: no such unit, or a depth below 0")
    refused(
      Seq(unit("a", 1), unit("b", 1)),
      Seq(Link(0, 1, 0, 0)),
      "link 0: b's input 0 is not an input left to a link"
    )
    refused(Seq(unit("a", 1), unit("b", 0, Seq(0))), Nil, "b's input 0: no link feeds it")
  }

  // atax's shape: mul -> sum -> mac, t held into mac's bank, A forked to mac through a fork link
  private val atax      =
    Seq(unit("mul", 2), unit("sum", 0, Seq(0)), UnitDesc("mac", 1, 1, 1, 0, None, Seq(0, 1), rows = 2))
  private val ataxLinks = Seq(Link(0, 1, 0, 1), Link(1, 2, 1, 1, hold = true))

  it should "give atax's one group its fork link and its held link" in {
    val d = GroupDesc("g", atax, ataxLinks, Seq(Seq(0)), Seq(ForkLink(0, 2, 0, 4)))
    assert(d.order == Seq(0, 1, 2)            && d.outputs == Seq(2))
    assert(d.forkIns == Seq(Nil, Nil, Seq(0)) && d.holding == Seq(false, false, true))
  }

  it should "join t's chain and the bank's by the fork's buffered branch, t still from L1" in {
    val twoChains = atax.updated(2, atax(2).copy(inputs = 1, linked = Seq(1), hold = Seq(0)))
    val d         = GroupDesc("g", twoChains, ataxLinks.take(1), Seq(Seq(0)), Seq(ForkLink(0, 2, 1, 4)))
    assert(d.outputs == Seq(1, 2) && d.chain == Seq(0, 0, 1))
  }

  it should "refuse a held link not into a bank or a wire, and a fork link of depth 0, not after its fork or on a fed input" in {
    val plain    = atax.updated(2, atax(2).copy(rows = 1))
    refused(plain, ataxLinks, "link 1: held, but mac has 1 row(s) and the link depth 1; a held link is a buffer")
    refused(atax, ataxLinks.updated(1, Link(1, 2, 1, 0, hold = true)), "the link depth 0; a held link is a buffer")
    val forks    = Seq(Seq(0))
    refused(atax, ataxLinks, "fork link 0: no such fork or unit, or a depth below 1", forks, Seq(ForkLink(0, 2, 0, 0)))
    val twoReads = atax.updated(2, atax(2).copy(inputs = 1, linked = Seq(1)))
    refused(twoReads, ataxLinks, "a fork gives one input to two or more units", forks) // one unit, no fork link
    val early = Seq(unit("mul", 1, Seq(1)), unit("sum", 0, Seq(0)), twoReads(2)) // a fork link into its own fork
    refused(early, ataxLinks, "fork link 0: unit 0 is not after the fork's units", forks, Seq(ForkLink(0, 0, 1, 2)))
    refused(
      atax,
      ataxLinks,
      "fork link 0: mac's input 1 is not an input left to a link, or another link feeds it",
      forks,
      Seq(ForkLink(0, 2, 1, 4))
    )
  }

  it should "take a halo on a reader or a link, and refuse one on no unit, a second, H 0, span 2, a bank or no source" in {
    def halo(units: Seq[UnitDesc], links: Seq[Link], hs: HaloDesc*) = GroupDesc("g", units, links, halos = hs)
    def no(units: Seq[UnitDesc], links: Seq[Link], why: String, hs: HaloDesc*) = {
      val e = intercept[IllegalArgumentException](halo(units, links, hs: _*))
      assert(e.getMessage.contains(why), e.getMessage)
    }
    val blur                                                                   = unit("blur", 2)
    val linked = Seq(unit("gray", 1), unit("blur", 0, Seq(0)))
    assert(halo(Seq(blur), Nil, HaloDesc(0, Some(1), 2)).haloOf(0).contains(HaloDesc(0, Some(1), 2)))
    val d      = halo(linked, Seq(Link(0, 1, 0, 0)), HaloDesc(1, None, 1))
    assert(d.haloEdge(0) && d.haloOf(0).isEmpty)
    no(Seq(blur), Nil, "halo on unit 3: no such unit", HaloDesc(3, Some(0), 1))
    no(Seq(blur), Nil, "a second halo; a unit takes one", HaloDesc(0, Some(0), 1), HaloDesc(0, Some(1), 1))
    no(Seq(blur), Nil, "held 0; a halo link holds 1 beat or more", HaloDesc(0, Some(0), 0))
    no(Seq(blur.copy(span = 2)), Nil, "into a unit of span 1 and no bank", HaloDesc(0, Some(0), 1))
    no(Seq(blur), Nil, "input 2 is not an outer input of its own", HaloDesc(0, Some(2), 1))
    no(Seq(blur), Nil, "fed by a link, but blur has no in-edge", HaloDesc(0, None, 1))
  }
}
