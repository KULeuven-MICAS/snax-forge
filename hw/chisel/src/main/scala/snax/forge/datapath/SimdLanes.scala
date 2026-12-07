package snax.forge.datapath

import chisel3._
import chisel3.util.{log2Ceil, PriorityEncoder}

import snax.forge.IntType
import snax.forge.elementwise.{ElementwiseAlu, ElementwiseOp}

/** `lanes` lanes of one op: the datapath of a SIMD unit, latency `stages` (0 by default), no pins but its scalars' and,
  * pipelined, `adv`.
  *
  * Data only: no valid, ready or counter. Its group's control unit (`ctrl.GroupCtrl`) decides when a beat is taken and
  * the result pushed; in that cycle `out` is the op on `a` and `b`, lane by lane. With one input (one stream) there is
  * no `b`: each lane's second operand is the constant `k` at `opType`, baked in at elaboration, so `out` is `op(a, k)`
  * (relu's `max(a, 0)`), or, with `kCsr`, the input pin `k` (opType's width, the unit's K CSR, written by the program
  * at run time); the module's name ends in `_k<k>` (`_km3` for -3), or `_kr`. Two inputs build the same module, by the
  * same name, as before `k` existed.
  *
  * ==axpby (op `SimdLanes.Axpby`)==
  *
  * Two inputs, per lane `k1 * a + k2 * b` at `opType` (`k2` unset: `k1 * a + b`), wrapped there and then cast into
  * `outType`. Each of `k1` and `k2` is a constant baked in at elaboration (`k1`, `k2`) or an input pin of opType's
  * width (`k1Csr`, `k2Csr`: the unit's K1 or K2 CSR); `k1` is one of the two, `k2` may be neither. The name ends in
  * `_axpby` and, per slot, `_k1<v>` (`_k1m3`) or `_k1r`, then `_k2<v>` or `_k2r`.
  *
  * ==axpbypcz (op `SimdLanes.Axpbypcz`)==
  *
  * Three inputs (a port `c`), per lane `(k1 * a + k2 * b + k3 * c) >> log2(d)` at `opType`: each of `k1`, `k2` and `k3`
  * baked, from its pin (`k1Csr`, `k2Csr`, `k3Csr`) or unset, an unset one no multiplier (the input itself); each
  * product and the sum the low opType bits, as axpby's; `d` a power of two, baked, the shift requant's (`d` = 1: none).
  * The name ends in `_axpbypcz`, then each slot's `_k1<v>` or `_k1r`, `_k2..`, `_k3..`, then `_d<v>`.
  *
  * ==requant (op `SimdLanes.Requant`)==
  *
  * One input, per lane `min(max(a >> log2(d), lo), hi)` at `opType`, `d`, `lo` and `hi` all baked: the shift arithmetic
  * at a signed opType and logical at an unsigned one, NumPy's floor `a // d`; min and max compare by opType's
  * signedness. The name ends in `_requant_d<d>_lo<lo>_hi<hi>` (`_lom5` for -5).
  *
  * ==threshold (op `SimdLanes.Threshold`)==
  *
  * One input, per lane `hi * min(max(a - k + 1, 0), 1)` at `opType`: a subtractor gives `a - k + 1`, wrapped at opType,
  * and the lane is `hi` where that is at least 1 by opType's signedness, else 0. `k` is baked or from its pin (`kCsr`),
  * `hi` baked. The name ends in `_threshold`, then `_k<k>` or `_kr`, then `_hi<hi>`.
  *
  * ==iexp (op `SimdLanes.Iexp`)==
  *
  * Two inputs, I-BERT's exp of a − b (b a row's max), all at `opType`, wrapping: t = b − a, z = t // k1 (floor, a
  * divider by the constant k1 > 0), r = t − k1 z its floor remainder, p = k2 − r (= −t + k1 z + k2), out = (p p + k3)
  * >> z, a variable shift (arithmetic at a signed opType), 0 where z is at least opType's width and p p + k3 unshifted
  * where z < 0 (a > b, outside its domain). k1, k2 and k3 baked. The name ends in `_iexp_k1<v>_k2<v>_k3<v>`.
  *
  * ==recip (op `SimdLanes.Recip`)==
  *
  * One input, per lane `k // a` at `opType`, NumPy's floor division (a negative quotient rounds down; the type's least
  * value over −1 wraps to itself) and 0 where a is 0; k baked or from its pin. A restoring divider of opType's width w
  * on the magnitudes: w iterations, each a shift of the remainder by one bit of |k|, a compare with |a| and a subtract,
  * one quotient bit each; then the sign and the floor (−q, or ~q = −q − 1 with a remainder) and the zero divisor. With
  * `stages` S ≥ 1 the w iterations split evenly, w / S a stage (S must divide w): between stages b and b + 1 a register
  * holds each lane's remainder (w bits), its b w / S quotient bits so far, |a| (w bits) and, at a signed opType,
  * whether the signs differ; the last stage ends in the output register. The dividend's bits are read from k in each
  * stage: a pin is a CSR, which a busy group holds. The name ends in `_recip`, then `_k<k>` or `_kr`.
  *
  * ==qmul and rqadd (ops `SimdLanes.Qmul`, `SimdLanes.Rqadd`)==
  *
  * Two inputs, per lane `min(max(a * b // d, lo), hi)` (qmul, the product the low opType bits) or `min(max(a // d + b,
  * lo), hi)` (rqadd, the sum wrapping), each as requant's: d a power of two, the shift arithmetic at a signed opType.
  *
  * ==d, lo and hi from their pins==
  *
  * requant's, qmul's and rqadd's `d`, `lo` and `hi` are each baked or from a pin of opType's width (`dCsr`, `loCsr`,
  * `hiCsr`: the unit's D, LO or HI CSR, written per task). d's pin holds d, a power of two, and the lanes shift by its
  * trailing zeros (`PriorityEncoder`: w − 1 for a d of 0, which no program writes). The name ends in `_dr`, `_lor`,
  * `_hir` in place of the value.
  *
  * ==stages==
  *
  * At `stages` S ≥ 1 the result goes through S registers per lane, which advance together on the pin `adv` (the group's
  * control unit's: its pipeline's valid bits move on the same enable), so `out` is the result of the inputs S advances
  * back; the latency is S. recip's registers sit inside its divider (above); every other op's are on its output, `S *
  * lanes * width(outType)` bits. At 0 the unit is the combinational block it was, by the same name; the name ends in
  * `_s<S>` otherwise.
  *
  * ==Types==
  *
  * Each lane runs NumPy's arithmetic: `a`, `b` and `c` are lanes of their own types, each extended to `opType` (the
  * operands' result type, chosen by Python) by its own signedness, the op runs at `opType` (min and max comparing by
  * its signedness), and the result is extended or wrapped into `outType`. Each lane of a plain op is an
  * `ElementwiseAlu` of the one op; the casts sit at its boundary. The products and sums of axpby and axpbypcz are the
  * low opType bits of the operands' (two's complement, the same at either signedness). Every type is fixed at
  * elaboration, and every baked slot must fit opType. With `narrowMul` each product, mul's and axpby's and axpbypcz's
  * `k * x`, is built at its operands' own widths (a baked k's the smallest signed type holding it, a pin's opType's)
  * where they fit opType, the same bits (`IntType.narrowProduct`); the name then ends in `_nm`.
  *
  * @param inTypes
  *   the inputs' types, `a`'s, `b`'s and `c`'s, or fewer, NumPy's names ("int32", "uint8"), from the unit's input
  *   ports' dtypes
  * @param opType
  *   the type the op runs at: NumPy's result type of `inTypes`, at least as wide as each (the unit's `opType`; a's type
  *   at one input)
  * @param outType
  *   `out`'s type, from the unit's output port's dtype
  * @param lanes
  *   elements per beat, the unit's input ports' lanes
  * @param op
  *   the op, `ElementwiseOp`'s encoding, or `SimdLanes.Axpby`, `Axpbypcz`, `Requant` or `Threshold` (the unit's
  *   `params.op`)
  * @param k
  *   one input's constant second operand, or threshold's `k`, which must fit `opType` (the unit's `params.k`); at one
  *   input but requant it or `kCsr`, refused otherwise
  * @param k1
  *   axpby's or axpbypcz's baked `k1` (the unit's `params.k1`), fitting `opType`
  * @param k2
  *   axpby's or axpbypcz's baked `k2` (the unit's `params.k2`), fitting `opType`
  * @param kCsr
  *   one input's `k` from the pin `k` (the unit's `scalars.k`)
  * @param k1Csr
  *   axpby's or axpbypcz's `k1` from the pin `k1` (the unit's `scalars.k1`)
  * @param k2Csr
  *   axpby's or axpbypcz's `k2` from the pin `k2` (the unit's `scalars.k2`)
  * @param k3
  *   axpbypcz's baked `k3` (the unit's `params.k3`), fitting `opType`
  * @param k3Csr
  *   axpbypcz's `k3` from the pin `k3` (the unit's `scalars.k3`)
  * @param d
  *   axpbypcz's and requant's divisor, a power of two at least 1 fitting `opType` (the unit's `params.d`)
  * @param lo
  *   requant's lower bound, fitting `opType` (the unit's `params.lo`)
  * @param hi
  *   requant's upper bound and threshold's output above it, fitting `opType` (the unit's `params.hi`)
  * @param narrowMul
  *   each product built at its operands' own widths where they fit `opType`; elsewhere the default's
  * @param stages
  *   the registers on the result, its latency (the unit's `params.stages`, 0 where absent)
  * @param dCsr
  *   requant's, qmul's or rqadd's `d` from the pin `d` (the unit's `scalars.d`)
  * @param loCsr
  *   their `lo` from the pin `lo` (the unit's `scalars.lo`)
  * @param hiCsr
  *   their `hi` from the pin `hi` (the unit's `scalars.hi`)
  */
class SimdLanes(
  val inTypes:   Seq[String]    = Seq("int32", "int32"),
  val opType:    String         = "int32",
  val outType:   String         = "int32",
  val lanes:     Int            = 4,
  val op:        Int            = ElementwiseOp.Add,
  val k:         Option[BigInt] = None,
  val k1:        Option[BigInt] = None,
  val k2:        Option[BigInt] = None,
  val kCsr:      Boolean        = false,
  val k1Csr:     Boolean        = false,
  val k2Csr:     Boolean        = false,
  val k3:        Option[BigInt] = None,
  val k3Csr:     Boolean        = false,
  val d:         Option[BigInt] = None,
  val lo:        Option[BigInt] = None,
  val hi:        Option[BigInt] = None,
  val narrowMul: Boolean        = false,
  val stages:    Int            = 0,
  val dCsr:      Boolean        = false,
  val loCsr:     Boolean        = false,
  val hiCsr:     Boolean        = false
) extends DatapathModule {
  require(
    Seq(1, 2, 3).contains(inTypes.size),
    s"inTypes must name a, b and c, a and b, or a alone, got ${inTypes.mkString(", ")}"
  )
  require(lanes > 0, s"lanes must be positive, got $lanes")
  private val n         = inTypes.size
  private val axpby     = op == SimdLanes.Axpby
  private val axpbypcz  = op == SimdLanes.Axpbypcz
  private val requant   = op == SimdLanes.Requant
  private val threshold = op == SimdLanes.Threshold
  private val iexp      = op == SimdLanes.Iexp
  private val recip     = op == SimdLanes.Recip
  private val qmul      = op == SimdLanes.Qmul
  private val rqadd     = op == SimdLanes.Rqadd
  private val clamps    = requant || qmul || rqadd // min(max(.. // d .., lo), hi): d, lo, hi baked or pins
  private val opn       = SimdLanes.opName(op)
  private val count     = Map(1 -> "one input", 2 -> "two inputs", 3 -> "three inputs")

  require(!axpby || n == 2, s"${SimdLanes.AxpbyName} takes two inputs")
  require(
    axpbypcz == (n == 3),
    if (axpbypcz) s"$opn takes three inputs" else s"three inputs are axpbypcz's, not $opn's"
  )
  require(!(requant || threshold || recip) || n == 1, s"$opn takes one input")
  require(!(iexp || qmul || rqadd) || n == 2, s"$opn takes two inputs")
  require(stages >= 0, s"stages must be 0 or more, got $stages")

  private val takesK = n == 1 && !requant
  require(!(kCsr && k.nonEmpty), s"k = ${k.getOrElse("")} is baked and read from its CSR too")
  require(
    takesK == (k.nonEmpty || kCsr),
    if (takesK && (threshold || recip)) s"$opn takes k, baked or from its CSR"
    else if (takesK) "one input takes the constant k"
    else if (requant) s"k = ${k.getOrElse("its CSR")} is not $opn's; it takes d, lo and hi"
    else s"k = ${k.getOrElse("its CSR")} is one input's constant; ${count(n)} take none"
  )
  require(
    axpby || axpbypcz || iexp || (k1.isEmpty && k2.isEmpty && !k1Csr && !k2Csr),
    s"k1 and k2 are ${SimdLanes.AxpbyName}'s, axpbypcz's and iexp's, not $opn's"
  )
  require(
    !iexp || (k1.nonEmpty && k2.nonEmpty && k3.nonEmpty && !k1Csr && !k2Csr && !k3Csr),
    s"$opn takes k1, k2 and k3, all baked"
  )
  for (x           <- k1 if iexp) require(x > 0, s"k1 = $x: $opn divides by k1, which must be positive")
  require(!axpby || (k1.nonEmpty != k1Csr), s"${SimdLanes.AxpbyName} takes k1, baked or from its CSR, not both")
  require(!(k1.nonEmpty && k1Csr), s"k1 = ${k1.getOrElse("")} is baked and read from its CSR too")
  require(!(k2.nonEmpty && k2Csr), s"k2 = ${k2.getOrElse("")} is baked and read from its CSR too")
  require(axpbypcz || iexp || (k3.isEmpty && !k3Csr), s"k3 is axpbypcz's and iexp's, not $opn's")
  require(!(k3.nonEmpty && k3Csr), s"k3 = ${k3.getOrElse("")} is baked and read from its CSR too")
  require(axpbypcz || clamps || d.isEmpty, s"d is axpbypcz's, requant's, qmul's and rqadd's, not $opn's")
  require(clamps || lo.isEmpty, s"lo is requant's, qmul's and rqadd's, not $opn's")
  require(clamps || threshold || hi.isEmpty, s"hi is requant's, qmul's, rqadd's and threshold's, not $opn's")
  require(clamps || !(dCsr || loCsr || hiCsr), s"d, lo and hi from their CSRs are requant's, qmul's and rqadd's")
  require(!axpbypcz || d.nonEmpty, s"$opn takes d, baked (1 for no shift)")
  for ((s, v, csr) <- Seq(("d", d, dCsr), ("lo", lo, loCsr), ("hi", hi, hiCsr)) if clamps) {
    require(v.nonEmpty || csr, s"$opn takes $s, baked or from its CSR")
    require(!(v.nonEmpty && csr), s"$s = ${v.get} is baked and read from its CSR too")
  }
  require(!threshold || hi.nonEmpty, s"$opn takes hi, baked")
  for (x           <- d)
    require(x >= 1 && (x & (x - 1)) == 0, s"d = $x must be a power of two at least 1: the lanes shift by log2(d)")

  private val ins = inTypes.map(IntType(_))
  private val opT = IntType(opType)
  private val res = IntType(outType)
  require(
    ins.forall(_.width <= opT.width),
    s"opType $opType must be at least as wide as each input (${inTypes.mkString(", ")})"
  )

  for {
    (s, v) <- Seq("k" -> k, "k1" -> k1, "k2" -> k2, "k3" -> k3, "d" -> d, "lo" -> lo, "hi" -> hi)
    x      <- v
  }
    require(SimdLanes.fits(x, opT), s"$s = $x does not fit opType $opType")

  private val w = opT.width
  require(
    !recip || stages == 0 || w % stages == 0,
    s"stages $stages: $opn's $w iterations split evenly over its stages, so stages must divide $w"
  )

  private def suffix(s: String, v: Option[BigInt], csr: Boolean = false): String =
    if (csr) s"_${s}r" else v.map(x => if (x < 0) s"_${s}m${-x}" else s"_$s$x").getOrElse("")

  /** Whether `k * x`, x input `i`, is built narrow: asked for, k baked (a pin is opType's width) and its type, the
    * smallest signed one holding it, and input i's fitting opType.
    */
  private def narrowK(v: Option[BigInt], csr: Boolean, i: Int): Boolean =
    narrowMul && !csr && v.flatMap(SimdLanes.kType).exists(IntType.narrowFits(_, ins(i), opT))

  /** mul's product is built narrow: two inputs that fit opType, or one and a narrow k. */
  private val narrowMulOp: Boolean =
    op == ElementwiseOp.Mul && (if (n == 2) narrowMul && IntType.narrowFits(ins(0), ins(1), opT)
                                else narrowK(k, kCsr, 0))

  /** Some product is built narrow; the name ends in `_nm`. */
  val narrow: Boolean = narrowMulOp || (axpby || axpbypcz) &&
    Seq((k1, k1Csr), (k2, k2Csr), (k3, k3Csr)).zipWithIndex.take(n).exists { case ((v, c), i) => narrowK(v, c, i) }

  override def desiredName: String =
    s"SimdLanes_${ins.map(_.tag).mkString("x")}_${opT.tag}_${res.tag}_n${lanes}_$opn" +
      suffix("k", k, kCsr) + suffix("k1", k1, k1Csr) + suffix("k2", k2, k2Csr) + suffix("k3", k3, k3Csr) +
      suffix("d", d, dCsr) + suffix("lo", lo, loCsr) + suffix("hi", hi, hiCsr) + (if (narrow) "_nm" else "") +
      (if (stages > 0) s"_s$stages" else "")

  val io = IO(new Bundle {
    val a   = Input(Vec(lanes, ins(0).lane))
    val b   = if (n >= 2) Some(Input(Vec(lanes, ins(1).lane))) else None
    val c   = if (n == 3) Some(Input(Vec(lanes, ins(2).lane))) else None
    val out = Output(Vec(lanes, res.lane))
    val k   = if (kCsr) Some(Input(UInt(opT.width.W))) else None
    val k1  = if (k1Csr) Some(Input(UInt(opT.width.W))) else None
    val k2  = if (k2Csr) Some(Input(UInt(opT.width.W))) else None
    val k3  = if (k3Csr) Some(Input(UInt(opT.width.W))) else None
    val d   = if (dCsr) Some(Input(UInt(opT.width.W))) else None
    val lo  = if (loCsr) Some(Input(UInt(opT.width.W))) else None
    val hi  = if (hiCsr) Some(Input(UInt(opT.width.W))) else None
    val adv = if (stages > 0) Some(Input(Bool())) else None
  })

  /** The lanes' results before the stage registers: `io.out` itself at stages 0 (recip pipelines inside its divider).
    */
  private val y = if (stages == 0 || recip) io.out else Wire(Vec(lanes, res.lane))

  /** `v` at opType, as its two's complement bits. */
  private def bits(v: BigInt): UInt = {
    val m = BigInt(1) << w
    (((v % m) + m) % m).U(w.W)
  }

  private def slot(v: Option[BigInt], pin: Option[UInt]): Option[UInt] = pin.orElse(v.map(bits))

  /** Input `i`'s lane `l`, extended to opType, as bits. */
  private def at(i: Int, l: Int): UInt = {
    val port = Seq(Some(io.a), io.b, io.c)(i).get
    IntType.cast(port(l), ins(i), opT).asUInt
  }

  // NB (D143): NumPy's floor `x // d` for d = 2^s: arithmetic at a signed opType, logical at an unsigned one
  private val shift = d.map(x => x.bitLength - 1).getOrElse(0)
  private def floorDiv(x: UInt): UInt =
    if (shift == 0) x
    else if (opT.signed) (x.asSInt >> shift).pad(w).asUInt
    else (x >> shift).pad(w)

  /** `x < y` at opType's signedness. */
  private def less(x: UInt, y: UInt): Bool = if (opT.signed) x.asSInt < y.asSInt else x < y

  private def out(l: Int, v: UInt): Unit = y(l) := IntType.cast(v(w - 1, 0), opT, res)

  // NB (D230): d from its pin, a power of two: NumPy's floor `x // d` is a shift by its trailing zeros
  private def floorDivBy(x: UInt, dv: Option[UInt]): UInt =
    dv match {
      case None      => floorDiv(x)
      case Some(pin) =>
        val tz = PriorityEncoder(pin.asBools)
        if (opT.signed) (x.asSInt >> tz).asUInt.pad(w)(w - 1, 0) else (x >> tz)(w - 1, 0)
    }

  /** NumPy's `min(max(q, lo), hi)`, in that order: lo > hi gives hi. */
  private def clamp(q: UInt, lb: UInt, hb: UInt): UInt = {
    val m = Mux(less(q, lb), lb, q)
    Mux(less(hb, m), hb, m)
  }

  /** `kx` at opType, the low bits of `k * x`; with no k, `x` itself (no multiplier). */
  private def term(kx: Option[UInt], x: UInt): UInt = kx.map(c => (c * x)(w - 1, 0)).getOrElse(x)

  /** Input `i`'s lane `l` times the baked `v`, built narrow (`narrowK`). */
  private def narrowTerm(v: BigInt, i: Int, l: Int): UInt = {
    val t    = SimdLanes.kType(v).get
    val port = Seq(Some(io.a), io.b, io.c)(i).get
    IntType.narrowProduct(v.S(t.width.W), t, port(l), ins(i), opT)
  }

  /** Slot `j`'s term on input `j`'s lane `l`: narrow where `narrowK`, else `term` on the slot `kx`. */
  private def termAt(j: Int, v: Option[BigInt], csr: Boolean, kx: Option[UInt], l: Int): UInt =
    if (narrowK(v, csr, j)) narrowTerm(v.get, j, l) else term(kx, at(j, l))

  if (axpby) {
    val s1 = slot(k1, io.k1)
    val s2 = slot(k2, io.k2)
    for (l <- 0 until lanes)
      out(l, termAt(0, k1, k1Csr, s1, l) + termAt(1, k2, k2Csr, s2, l))
  } else if (axpbypcz) {
    val ks   = Seq(slot(k1, io.k1), slot(k2, io.k2), slot(k3, io.k3))
    val vals = Seq((k1, k1Csr), (k2, k2Csr), (k3, k3Csr))
    for (l <- 0 until lanes) {
      val sum =
        (0 until 3).map(i => termAt(i, vals(i)._1, vals(i)._2, ks(i), l)).reduce((x, y) => (x + y)(w - 1, 0))
      out(l, floorDiv(sum))
    }
  } else if (requant && !(dCsr || loCsr || hiCsr)) {
    val (lb, hb) = (bits(lo.get), bits(hi.get))
    for (l <- 0 until lanes) {
      val q = floorDiv(at(0, l))
      // NB (D143): min(max(q, lo), hi), in that order, as NumPy's: lo > hi gives hi
      val m = Mux(less(q, lb), lb, q)
      out(l, Mux(less(hb, m), hb, m))
    }
  } else if (clamps) {
    val (lb, hb) = (slot(lo, io.lo).get, slot(hi, io.hi).get)
    for (l <- 0 until lanes) {
      val q =
        if (requant) floorDivBy(at(0, l), io.d)
        else if (qmul) floorDivBy((at(0, l) * at(1, l))(w - 1, 0), io.d)
        else (floorDivBy(at(0, l), io.d) + at(1, l))(w - 1, 0)
      out(l, clamp(q, lb, hb))
    }
  } else if (iexp) {
    val (c1, c2, c3) = (k1.get, bits(k2.get), bits(k3.get))
    val sh           = log2Ceil(w)
    for (l <- 0 until lanes) {
      val t       = (at(1, l) - at(0, l))(w - 1, 0)
      // NB (D143): z = t // k1 floored, r its remainder in [0, k1): Chisel's / and % truncate toward 0
      val (z, r)  =
        if (opT.signed) {
          val (q0, r0) = (t.asSInt / c1.S((w + 1).W), t.asSInt % c1.S((w + 1).W))
          val down     = r0 < 0.S
          (Mux(down, q0 - 1.S, q0).asUInt.pad(w)(w - 1, 0), Mux(down, r0 + c1.S((w + 1).W), r0).asUInt.pad(w)(w - 1, 0))
        } else ((t / c1.U).pad(w)(w - 1, 0), (t % c1.U).pad(w)(w - 1, 0))
      val p       = (c2 - r)(w - 1, 0)
      val v       = (p * p + c3)(w - 1, 0)
      val big     = if (opT.signed) z.asSInt >= w.S else z >= w.U
      val neg     = if (opT.signed) z(w - 1) else false.B
      val by      = z(sh - 1, 0)
      val shifted = if (opT.signed) (v.asSInt >> by).asUInt.pad(w)(w - 1, 0) else (v >> by)(w - 1, 0)
      out(l, Mux(big, 0.U(w.W), Mux(neg, v, shifted)))
    }
  } else if (recip) {
    divider(slot(k, io.k).get)
  } else if (threshold) {
    val kk = slot(k, io.k).get
    val hb = bits(hi.get)
    for (l <- 0 until lanes) {
      // NB (D143): a - k + 1 wraps at opType, as NumPy's; a comparator a >= k differs at the type's ends
      val delta = (at(0, l) - kk + 1.U)(w - 1, 0)
      val pos   = if (opT.signed) delta.asSInt > 0.S else delta =/= 0.U
      out(l, Mux(pos, hb, 0.U(w.W)))
    }
  } else if (narrowMulOp) {
    for (l <- 0 until lanes) {
      val y = if (n == 2) IntType.narrowProduct(io.a(l), ins(0), io.b.get(l), ins(1), opT) else narrowTerm(k.get, 0, l)
      out(l, y)
    }
  } else {
    val kOperand = slot(k, io.k)
    val alus     = Seq.fill(lanes)(Module(new ElementwiseAlu(w, op, opT.signed)))
    alus.zipWithIndex.foreach { case (alu, l) =>
      alu.io.a := at(0, l)
      alu.io.b := (if (n == 2) at(1, l) else kOperand.get)
      y(l)     := IntType.cast(alu.io.out, opT, res)
    }
  }

  // The stage registers on the result (but recip's, inside its divider): S per lane, advancing together on `adv`
  if (stages > 0 && !recip) {
    val regs = Seq.fill(stages)(RegInit(VecInit(Seq.fill(lanes)(0.U(res.width.W)))))
    for ((r, i) <- regs.zipWithIndex) when(io.adv.get) {
      for (l <- 0 until lanes) r(l) := (if (i == 0) y(l).asUInt else regs(i - 1)(l))
    }
    for (l      <- 0 until lanes) io.out(l) := regs.last(l).asTypeOf(res.lane)
  }

  /** recip's restoring divider on every lane, `k // a` floored, 0 where a is 0; pipelined over `stages` (docstring). */
  private def divider(kk: UInt): Unit = {
    val sgn = opT.signed
    def mag(x: UInt): UInt = if (sgn) Mux(x(w - 1), (0.U(w.W) - x)(w - 1, 0), x) else x
    // NB (D229): |k| is read in every stage, not carried with each result: a slot's CSR holds still while results are
    // in flight (the shell holds CSR writes while the group is busy), as SNAX-GVSoC's recip, k at the firing, assumes
    val num = mag(kk)
    val per = if (stages == 0) w else w / stages
    for (l <- 0 until lanes) {
      val a0  = at(0, l)
      var rem = 0.U(w.W)
      var q   = 0.U(0.W)
      var dv  = mag(a0)
      var ng  = if (sgn) kk(w - 1) ^ a0(w - 1) else false.B
      for (i <- 0 until w) {
        val sh = rem ## num(w - 1 - i)
        val ge = sh >= dv
        rem = Mux(ge, sh - dv, sh)(w - 1, 0)
        q   = if (i == 0) ge.asUInt else q ## ge
        val boundary = (i + 1) % per == 0 && i + 1 < w
        if (stages > 0 && boundary) { // a stage ends: remainder, quotient so far, |a| and the signs registered
          def reg(x: UInt): UInt = { val r = RegInit(0.U(x.getWidth.W)); when(io.adv.get) { r := x }; r }
          rem         = reg(rem); q = reg(q); dv = reg(dv)
          if (sgn) ng = reg(ng.asUInt).asBool
        }
      }
      // NB (D143): NumPy's floor: -q, or -q - 1 (= ~q) with a remainder, where the signs differ; 0 over a 0
      val signed = if (sgn) Mux(ng, Mux(rem =/= 0.U, ~q, (0.U(w.W) - q)(w - 1, 0)), q) else q
      val v = IntType.cast(Mux(dv === 0.U, 0.U(w.W), signed), opT, res)
      if (stages == 0) io.out(l) := v
      else {
        val r = RegInit(0.U(res.width.W))
        when(io.adv.get) { r := v.asUInt }
        io.out(l) := r.asTypeOf(res.lane)
      }
    }
  }
}

object SimdLanes {

  /** axpby's encoding in `op`, past `ElementwiseOp`'s: `k1 * a + k2 * b`, no `ElementwiseAlu`. */
  val Axpby: Int = 8

  /** axpbypcz's: `(k1 * a + k2 * b + k3 * c) >> log2(d)`. */
  val Axpbypcz: Int = 9

  /** requant's: `min(max(a >> log2(d), lo), hi)`. */
  val Requant: Int = 10

  /** threshold's: `hi * min(max(a - k + 1, 0), 1)`. */
  val Threshold: Int = 11

  /** iexp's: I-BERT's exp, `(p * p + k3) >> z`, z = (b - a) // k1, p = a - b + k1 z + k2. */
  val Iexp: Int = 12

  /** recip's: `k // a`, 0 where a is 0. */
  val Recip: Int = 13

  /** qmul's: `min(max(a * b >> log2(d), lo), hi)`. */
  val Qmul: Int = 14

  /** rqadd's: `min(max((a >> log2(d)) + b, lo), hi)`. */
  val Rqadd: Int = 15

  val AxpbyName = "axpby"

  /** The ops of their own past `ElementwiseOp`'s, encoding -> name. */
  val Named: Map[Int, String] =
    Map(
      Axpby     -> AxpbyName,
      Axpbypcz  -> "axpbypcz",
      Requant   -> "requant",
      Threshold -> "threshold",
      Iexp      -> "iexp",
      Recip     -> "recip",
      Qmul      -> "qmul",
      Rqadd     -> "rqadd"
    )

  /** The op names `params.op` takes past `ElementwiseOp`'s, in encoding order. */
  val NamedNames: Seq[String] = Named.toSeq.sortBy(_._1).map(_._2)

  /** The op's name: `ElementwiseOp`'s, or one of `Named`. */
  def opName(op: Int): String = Named.getOrElse(op, ElementwiseOp.name(op))

  /** The encoding of the op named `name` (`params.op`). */
  def opByName(name: String): Int =
    Named.collectFirst { case (e, n) if n == name => e }.getOrElse(ElementwiseOp.byName(name))

  /** A baked k's type for a narrow product: the smallest signed type that holds it, if one does. */
  def kType(v: BigInt): Option[IntType] = IntType.widths.map(IntType(_, signed = true)).find(fits(v, _))

  /** `v` is one of `t`'s values. */
  def fits(v: BigInt, t: IntType): Boolean =
    if (t.signed) v >= -(BigInt(1) << (t.width - 1)) && v < (BigInt(1) << (t.width - 1))
    else v          >= 0                             && v < (BigInt(1) << t.width)
}
