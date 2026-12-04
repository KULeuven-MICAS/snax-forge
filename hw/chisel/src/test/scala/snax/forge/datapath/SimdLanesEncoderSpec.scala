package snax.forge.datapath

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, IntType, LaneBits, Rand, Seeds}
import snax.forge.elementwise.{ElementwiseModel, ElementwiseOp}

/** `SimdLanes` at the encoder's ops, with d, lo and hi from their pins, and pipelined (`stages`), against `Model`,
  * written from the ops' definitions in values (CONTRACTS, "Block runtime model"), not bits: iexp (t = b − a, z = t //
  * k1, p = −t + k1 z + k2, (p p + k3) >> z, 0 at z ≥ the op type's width, unshifted at z < 0), recip (`k // a` floored,
  * 0 at a = 0), qmul (`min(max(a * b // d, lo), hi)`), rqadd (`min(max(a // d + b, lo), hi)`) and requant, every step
  * at the op type, wrapping. Names and refusals; the encoder's worked lanes (iexp 686 at a = b and 343 at t = 11, recip
  * 2^23 // 1027 = 8168, qmul (16490, 8168) at d 2^23 = 16); per seed iexp over int8 scores below a row's max (a fifth
  * above it) at the encoder's types and others, recip at int32 (a negative, zero and at the type's ends, k baked, 2^23
  * or from its pin) at stages 0, 1, 4 and 8 and at int8 and uint16, qmul and rqadd at the encoder's types with d, lo
  * and hi baked and from pins, requant with pins, a quarter of the inputs at their types' ends; and plain ops at random
  * stages. The driver advances `adv` at random: `out` is the model's value of the inputs `stages` advances back (0 from
  * reset); a CSR slot is written again every few beats, recip's in-flight results then unchecked (its pin is read in
  * every stage, and a busy group holds the CSR).
  */
class SimdLanesEncoderSpec extends AnyFlatSpec with ForgeTester {

  /** One config: types, lanes, slots (a baked value, or None and its pin), stages. */
  private case class Cfg(
    op:     Int,
    ins:    Seq[IntType],
    opT:    IntType,
    out:    IntType,
    lanes:  Int,
    k:      Option[BigInt]      = None,
    kCsr:   Boolean             = false,
    ks:     Seq[Option[BigInt]] = Seq(None, None, None),
    d:      Option[BigInt]      = None,
    lo:     Option[BigInt]      = None,
    hi:     Option[BigInt]      = None,
    dCsr:   Boolean             = false,
    loCsr:  Boolean             = false,
    hiCsr:  Boolean             = false,
    stages: Int                 = 0
  ) {
    def build: SimdLanes =
      new SimdLanes(
        ins.map(_.name),
        opT.name,
        out.name,
        lanes,
        op,
        k,
        ks(0),
        ks(1),
        kCsr,
        false,
        false,
        ks(2),
        false,
        d,
        lo,
        hi,
        false,
        stages,
        dCsr,
        loCsr,
        hiCsr
      )

    def clue: String = {
      def s(v: Option[BigInt], csr: Boolean) = if (csr) "csr" else v.fold("-")(_.toString)
      s"${SimdLanes.opName(op)} ${ins.map(_.name).mkString(" ")} -> ${opT.name} -> ${out.name}, $lanes lanes, k " +
        s"${s(k, kCsr)}, ks ${ks.map(s(_, false)).mkString(" ")}, d ${s(d, dCsr)}, lo ${s(lo, loCsr)}, hi " +
        s"${s(hi, hiCsr)}, stages $stages"
    }
  }

  private object Model {

    /** The integer of type `t` with bits `v`. */
    def value(v: BigInt, t: IntType): BigInt = if (t.signed) LaneBits.signed(v, t.width) else v & LaneBits.mask(t.width)

    /** Any integer wrapped into `t` (`astype`). */
    def wrap(v: BigInt, t: IntType): BigInt = value(v & LaneBits.mask(t.width), t)

    /** NumPy's `x // d`, rounded towards minus infinity. */
    def floorDiv(x: BigInt, d: BigInt): BigInt = {
      val (q, r) = x /% d
      if (r != 0 && (r < 0) != (d < 0)) q - 1 else q
    }

    /** One lane: the inputs `xs` as bits of `c.ins`, the CSR slots as values of the op type; bits of `c.out`. */
    def lane(c: Cfg, xs: Seq[BigInt], csr: Map[String, BigInt]): BigInt = {
      val t = c.opT
      val v = xs.zip(c.ins).map { case (x, ti) => wrap(value(x, ti), t) }
      def slot(s:  String, baked: Option[BigInt]) = csr.get(s).orElse(baked).get
      def clamp(q: BigInt) = q.max(slot("lo", c.lo)).min(slot("hi", c.hi))
      val r = c.op match {
        case SimdLanes.Iexp    =>
          val Seq(k1, k2, k3) = c.ks.map(_.get)
          val gap             = wrap(v(1) - v(0), t)
          val z               = floorDiv(gap, k1)
          val e               = wrap(wrap(-gap + k1 * z + k2, t).pow(2) + k3, t)
          if (z >= t.width) BigInt(0) else if (z < 0) e else e >> z.toInt
        case SimdLanes.Recip   => if (v(0) == 0) BigInt(0) else wrap(floorDiv(slot("k", c.k), v(0)), t)
        case SimdLanes.Qmul    => clamp(floorDiv(wrap(v(0) * v(1), t), slot("d", c.d)))
        case SimdLanes.Rqadd   => clamp(wrap(floorDiv(v(0), slot("d", c.d)) + v(1), t))
        case SimdLanes.Requant => clamp(floorDiv(v(0), slot("d", c.d)))
        case op                => // a plain op on two streams
          return ElementwiseModel.numpy(op, xs(0), xs(1), c.ins(0), c.ins(1), t, c.out)
      }
      wrap(r, t) & LaneBits.mask(c.out.width)
    }
  }

  private def range(t: IntType): (BigInt, BigInt) =
    if (t.signed) (-(BigInt(1) << (t.width - 1)), (BigInt(1) << (t.width - 1)) - 1)
    else (BigInt(0), LaneBits.mask(t.width))

  /** The largest power of two `t` holds as a positive value. */
  private def dMax(t: IntType): BigInt = BigInt(1) << (t.width - (if (t.signed) 2 else 1))

  /** A value of `t`: a quarter at its ends (its min, max, 0, ±1), else random. */
  private def any(r: Rand, t: IntType): BigInt =
    if (r.chance(0.25))
      r.pick(Seq(range(t)._1, range(t)._2, BigInt(0), BigInt(1), if (t.signed) BigInt(-1) else BigInt(2)))
    else Model.value(r.word(t.width), t)

  /** `c` over `beats` beats of inputs from `gen` (values per lane, each input's), each lane against `Model` at its
    * latency, `adv` high with probability `p`; every CSR slot written again every `every` beats by `csrOf`.
    */
  private def drive(
    r:     Rand,
    c:     Cfg,
    gen:   () => Seq[BigInt],
    csrOf: String => BigInt,
    beats: Int    = 48,
    every: Int    = 7,
    p:     Double = 0.7
  ): Unit =
    test(c.build) { dut =>
      val pins = Seq("k" -> dut.io.k, "d" -> dut.io.d, "lo" -> dut.io.lo, "hi" -> dut.io.hi).collect {
        case (s, Some(x)) => s -> x
      }
      assert(dut.io.adv.isDefined == (c.stages > 0), s"${c.clue}: adv at stages ${c.stages}")
      var csr  = Map.empty[String, BigInt]
      // the results in flight, newest first: Some(lanes), or None where unchecked
      var q    = Vector.fill(c.stages)(Option(Seq.fill(c.lanes)(BigInt(0))))
      for (beat <- 0 until beats) {
        if (beat % every == 0 && pins.nonEmpty) {
          for ((s, x) <- pins) {
            val v = csrOf(s)
            csr += s -> v
            LaneBits.poke(x, v & LaneBits.mask(c.opT.width))
          }
          // NB (D221): recip reads its pin in every stage; a busy group never writes it
          if (c.op == SimdLanes.Recip && beat > 0 && c.stages > 0) q = q.init.map(_ => None) :+ q.last
        }
        val xs = Seq.fill(c.lanes)(gen().zip(c.ins).map { case (v, t) => v & LaneBits.mask(t.width) })
        val port = Seq(Some(dut.io.a), dut.io.b, dut.io.c)
        for {
          l <- 0 until c.lanes
          i <- c.ins.indices
        } LaneBits.poke(port(i).get(l), xs(l)(i))
        val now = xs.map(Model.lane(c, _, csr))
        val adv = c.stages > 0 && r.chance(p)
        dut.io.adv.foreach(_.poke(adv.B))
        for {
          want <- if (c.stages == 0) Some(now) else q.last
          l    <- 0 until c.lanes
        } {
          val got = LaneBits.peek(dut.io.out(l))
          assert(got == want(l), s"${c.clue}, beat $beat, lane $l: csr $csr: $got, the model ${want(l)}")
        }
        if (adv) q = Some(now) +: q.init
        dut.clock.step()
      }
    }

  /** The given lanes of `c` at stages 0, inputs and outputs as values. */
  private def worked(c: Cfg, xs: Seq[Seq[BigInt]], want: Seq[BigInt]): Unit = {
    val bits = xs.map(_.zip(c.ins).map { case (v, t) => v & LaneBits.mask(t.width) })
    assert(bits.map(x => Model.value(Model.lane(c, x, Map.empty), c.out)) == want, s"${c.clue}: the model")
    test(c.build) { dut =>
      val port = Seq(Some(dut.io.a), dut.io.b)
      for {
        l <- bits.indices
        i <- c.ins.indices
      } LaneBits.poke(port(i).get(l), bits(l)(i))
      val got = bits.indices.map(l => Model.value(LaneBits.peek(dut.io.out(l)), c.out))
      assert(got == want, s"${c.clue}: lanes $got, NumPy $want")
    }
  }

  private val (i64, i32, i16, i8, u16, u8) =
    (IntType("int64"), IntType("int32"), IntType("int16"), IntType("int8"), IntType("uint16"), IntType("uint8"))

  private def big(xs: Long*): Seq[BigInt] = xs.map(BigInt(_))

  /** The encoder's iexp: int8 score and row max at int32 into int16, k1 11, k2 21, k3 245. */
  private def encIexp(lanes: Int, stages: Int = 0) =
    Cfg(SimdLanes.Iexp, Seq(i8, i8), i32, i16, lanes, ks = big(11, 21, 245).map(Some(_)), stages = stages)

  private val Two23 = BigInt(1) << 23

  private def nameOf(body: => SimdLanes): String =
    raw"module (SimdLanes\w*)".r.findFirstMatchIn(circt.stage.ChiselStage.emitCHIRRTL(body)).get.group(1)

  private def refused(body: => SimdLanes, text: String): Unit = {
    val e = intercept[Exception](circt.stage.ChiselStage.emitCHIRRTL(body))
    assert(e.getMessage.contains(text), e.getMessage)
  }

  behavior of "SimdLanes at the encoder's ops"

  it should "name each op, each slot from its pin with r, and its stages" in {
    assert(nameOf(encIexp(4).build) == "SimdLanes_i8xi8_i32_i16_n4_iexp_k111_k221_k3245")
    assert(
      nameOf(Cfg(SimdLanes.Recip, Seq(i32), i32, i32, 2, Some(Two23), stages = 4).build) ==
        "SimdLanes_i32_i32_i32_n2_recip_k8388608_s4"
    )
    assert(
      nameOf(Cfg(SimdLanes.Recip, Seq(i32), i32, i32, 2, kCsr = true).build) == "SimdLanes_i32_i32_i32_n2_recip_kr"
    )
    assert(
      nameOf(Cfg(SimdLanes.Qmul, Seq(i32, i32), i32, i8, 1, d = Some(Two23), lo = Some(-128), hi = Some(127)).build) ==
        "SimdLanes_i32xi32_i32_i8_n1_qmul_d8388608_lom128_hi127"
    )
    assert(
      nameOf(Cfg(SimdLanes.Rqadd, Seq(i32, i8), i32, i8, 1, dCsr = true, loCsr = true, hiCsr = true).build) ==
        "SimdLanes_i32xi8_i32_i8_n1_rqadd_dr_lor_hir"
    )
    assert(
      nameOf(Cfg(ElementwiseOp.Add, Seq(i32, i32), i32, i32, 4, stages = 2).build) ==
        "SimdLanes_i32xi32_i32_i32_n4_add_s2"
    )
  }

  it should "refuse a missing or doubled slot, a k1 not positive, the wrong streams and recip's uneven stages" in {
    refused(Cfg(SimdLanes.Iexp, Seq(i8, i8), i32, i16, 1, ks = big(0, 21, 245).map(Some(_))).build, "must be positive")
    refused(Cfg(SimdLanes.Iexp, Seq(i8, i8), i32, i16, 1, ks = Seq(Some(11), Some(21), None)).build, "k1, k2 and k3")
    refused(Cfg(SimdLanes.Iexp, Seq(i8), i32, i16, 1, ks = big(11, 21, 245).map(Some(_))).build, "takes two inputs")
    refused(Cfg(SimdLanes.Recip, Seq(i32), i32, i32, 1).build, "recip takes k")
    refused(Cfg(SimdLanes.Recip, Seq(i32), i32, i32, 1, Some(7), stages = 3).build, "stages must divide 32")
    refused(Cfg(SimdLanes.Qmul, Seq(i32, i32), i32, i8, 1, d = Some(4), lo = Some(0)).build, "qmul takes hi")
    refused(
      Cfg(SimdLanes.Qmul, Seq(i32, i32), i32, i8, 1, d = Some(4), lo = Some(0), hi = Some(1), hiCsr = true).build,
      "hi = 1 is baked and read from its CSR too"
    )
    refused(Cfg(ElementwiseOp.Add, Seq(i32, i32), i32, i32, 1, dCsr = true).build, "are requant's, qmul's and rqadd's")
    refused(Cfg(SimdLanes.Rqadd, Seq(i32), i32, i8, 1, d = Some(4), lo = Some(0), hi = Some(1)).build, "two inputs")
  }

  it should "give the encoder's worked lanes: iexp 686 and 343, recip 8168, qmul 16" in {
    worked(encIexp(3), Seq(big(5, 5), big(-6, 5), big(-128, -128)), big(686, 343, 686))
    worked(Cfg(SimdLanes.Recip, Seq(i32), i32, i32, 2, Some(Two23)), Seq(big(1027), big(686)), big(8168, 12228))
    worked(
      Cfg(SimdLanes.Qmul, Seq(i32, i32), i32, i8, 1, d = Some(Two23), lo = Some(-128), hi = Some(127)),
      Seq(big(16490, 8168)),
      big(16)
    )
  }

  /** The encoder's iexp inputs: a row max b and a score a at most b, a fifth anywhere (a > b: outside its domain). */
  private def scores(r: Rand): () => Seq[BigInt] =
    () => {
      val b = any(r, i8)
      val a = if (r.chance(0.2)) any(r, i8) else range(i8)._1 + BigInt(r.between(0, (b - range(i8)._1).toInt))
      Seq(a, b)
    }

  for (seed <- Seeds())
    it should s"give the model's iexp over scores below a row's max (seed $seed)" in Seeds.run(seed) { r =>
      for (lanes       <- Seq(1, 4, 8)) drive(r, encIexp(lanes), scores(r), _ => BigInt(0))
      // other types and constants: int16 at int32, uint8 at uint16 (z reaches the width at k1 1), int8 at int64
      for ((ti, t, to) <- Seq((i16, i32, i32), (u8, u16, u16), (i8, i64, i32))) {
        val small = if (t.signed) i8 else u8
        val ks    = Seq(BigInt(r.pick(Seq(1, 2, 3, 11, 50))), any(r, small), any(r, small)).map(Some(_))
        drive(
          r,
          Cfg(SimdLanes.Iexp, Seq(ti, ti), t, to, r.pick(Seq(1, 4)), ks = ks),
          () => Seq(any(r, ti), any(r, ti)),
          _ => 0
        )
      }
    }

  for (seed <- Seeds())
    it should s"give the model's recip at stages 0, 1, 4 and 8, int32, int8 and uint16 (seed $seed)" in Seeds.run(
      seed
    ) { r =>
      for (stages              <- Seq(0, 1, 4, 8)) {
        val (k, csr) = r.between(0, 2) match {
          case 0 => (Some(Two23), false)
          case 1 => (Some(any(r, i32)), false)
          case _ => (None, true)
        }
        drive(
          r,
          Cfg(SimdLanes.Recip, Seq(i32), i32, i32, r.pick(Seq(1, 4)), k, csr, stages = stages),
          () => Seq(if (r.chance(0.4)) BigInt(r.between(686, 21952)) else any(r, i32)),
          _ => any(r, i32)
        )
      }
      for ((ti, t, to, stages) <- Seq((i8, i8, i8, 2), (i8, i8, i8, 8), (u16, u16, u16, 4), (i16, i32, i16, 1)))
        drive(
          r,
          Cfg(SimdLanes.Recip, Seq(ti), t, to, r.pick(Seq(1, 4)), kCsr = true, stages = stages),
          () => Seq(any(r, ti)),
          _ => any(r, t)
        )
    }

  /** A slot of `t` baked (Some, false) or from its pin (None, true). */
  private def slotOf(r: Rand, v: BigInt): (Option[BigInt], Boolean) =
    if (r.chance(0.5)) (Some(v), false) else (None, true)

  for (seed <- Seeds())
    it should s"give the model's qmul, rqadd and requant, d, lo and hi baked and from pins (seed $seed)" in Seeds.run(
      seed
    ) { r =>
      def pow2(t: IntType) = BigInt(1) << r.between(0, dMax(t).bitLength - 1)
      // the encoder's: qmul at d 2^23 into int8, rqadd at d 256 or 1024 with an int8 b, then random types and slots
      val cases = Seq(
        (SimdLanes.Qmul, Seq(i32, i32), i32, i8, Two23, BigInt(-128), BigInt(127)),
        (SimdLanes.Rqadd, Seq(i32, i8), i32, i8, BigInt(r.pick(Seq(256, 1024))), BigInt(-128), BigInt(127)),
        (SimdLanes.Requant, Seq(i32), i32, i8, BigInt(1024), BigInt(0), BigInt(127)),
        (SimdLanes.Qmul, Seq(i16, i16), i32, i16, pow2(i32), any(r, i16), any(r, i16)),
        (SimdLanes.Rqadd, Seq(u16, u8), u16, u8, pow2(u16), any(r, u16), any(r, u16)),
        (SimdLanes.Requant, Seq(i64), i64, i32, pow2(i64), any(r, i64), any(r, i64))
      )
      for {
        (op, ins, t, to, d, lo, hi) <- cases
        pins                        <- Seq(false, true)
      } {
        val Seq((dv, dc), (lv, lc), (hv, hc)) =
          Seq(d, lo, hi).map(v => if (pins) slotOf(r, v) else (Some(v), false))
        val c = Cfg(op, ins, t, to, r.pick(Seq(1, 4, 8)), d = dv, lo = lv, hi = hv, dCsr = dc, loCsr = lc, hiCsr = hc)
        // encoder-sized operands half the time (a probability times f, a sum of a few int8s), else any
        def operand(ti: IntType) = if (ti == i32 && r.chance(0.5)) BigInt(r.between(0, 1 << 24)) else any(r, ti)
        drive(
          r,
          c,
          () => ins.map(operand),
          { case "d" => if (r.chance(0.25)) r.pick(Seq(BigInt(1), dMax(t))) else pow2(t); case _ => any(r, t) }
        )
      }
    }

  for (seed <- Seeds())
    it should s"delay every op by its stages, advancing on adv (seed $seed)" in Seeds.run(seed) { r =>
      for (_ <- 0 until 4) {
        val (ta, tb) =
          (IntType(r.pick(IntType.names.filter(_ != "uint64"))), IntType(r.pick(Seq("int8", "int16", "int32"))))
        val t        = ElementwiseModel.resultType(ta, tb)
        val c        = Cfg(
          r.pick(ElementwiseOp.all),
          Seq(ta, tb),
          t,
          IntType(r.pick(IntType.names)),
          r.pick(Seq(1, 2, 4)),
          stages = r.between(1, 5)
        )
        drive(r, c, () => Seq(any(r, ta), any(r, tb)), _ => 0, p = r.pick(Seq(0.3, 0.7, 1.0)))
      }
      drive(r, encIexp(4, stages = 3), scores(r), _ => 0)
      drive(
        r,
        Cfg(SimdLanes.Qmul, Seq(i32, i32), i32, i8, 2, dCsr = true, loCsr = true, hiCsr = true, stages = 2),
        () => Seq(any(r, i32), any(r, i32)),
        { case "d" => BigInt(1) << r.between(0, 29); case _ => any(r, i32) }
      )
    }
}
