package snax.forge.datapath

import chisel3._

import snax.forge.IntType

/** The datapath of a fold: the `accumulate` BRM's sum, latency 1, pins `fire` and `first`.
  *
  * Data and enables only: no valid, ready or counter. Each input beat is `lanes` elements of `inType`; each is cast to
  * `outType` (NumPy's fold: sign-extended from a signed `inType`, zero-extended from an unsigned one) and a
  * combinational tree of `lanes` → 1 adders sums them, wrapping at `outType`. On `fire` the register `acc` takes the
  * beat's sum when `first` (a job's first beat) and adds it otherwise; `out` is `acc`. Its group's control unit
  * (`ctrl.GroupCtrl`, L 1) pushes `out` in the cycle after a job's last beat fires, and may fire the next job's first
  * beat in that same cycle, since `acc` changes only at the cycle's end: no drain cycle.
  *
  * Seeded (`seed`), it has one more input, `seed`, one element of `outType` read once per job: a job's first beat
  * starts from it, acc ← seed + tree(in), so the job's sum is the seed's plus its beats'. The control unit holds the
  * first beat until the seed is valid and takes the seed with that firing (`ctrl.GroupRule`). Unseeded it is the block
  * it was, the same RTL.
  *
  * At `op` max (a row's max, the encoder's softmax) the tree and the register take the larger by outType's signedness
  * in place of the sum: acc ← first ? tree(in) : max(acc, tree(in)), seeded max(first ? seed : acc, tree(in)); the
  * module's name ends in `_max`. At add the RTL and the name are as before.
  *
  * @param inType
  *   the input's type, NumPy's name ("int32", "uint8"), from the unit's input port's dtype
  * @param outType
  *   the output's type, from the unit's output port's dtype, at least as wide as `inType`: the tree and the register
  *   run at it, wrapping as NumPy's sum into it does
  * @param lanes
  *   elements per input beat, the unit's input port's lanes
  * @param seed
  *   whether the unit has a seed port (the BRM's `seed`)
  * @param op
  *   the fold, `add` or `max` (the unit's `params.op`)
  */
class TreeAccumulate(
  val inType:  String  = "int32",
  val outType: String  = "int32",
  val lanes:   Int     = 1,
  val seed:    Boolean = false,
  val op:      String  = "add"
) extends DatapathModule {
  require(lanes > 0, s"lanes must be positive, got $lanes")
  require(TreeAccumulate.Ops.contains(op), s"op $op: TreeAccumulate folds with ${TreeAccumulate.Ops.mkString(" or ")}")
  private val isMax = op == "max"

  private val inT  = IntType(inType)
  private val outT = IntType(outType)
  require(
    outT.width >= inT.width,
    s"outType $outType must be at least as wide as inType $inType, otherwise every lane is truncated on the way in"
  )

  override def desiredName: String =
    s"TreeAccumulate_${inT.tag}_${outT.tag}_n${lanes}${if (seed) "_seed" else ""}${if (isMax) "_max" else ""}"

  val io = IO(new Bundle {
    val in    = Input(Vec(lanes, inT.lane))
    val seed  = Option.when(TreeAccumulate.this.seed)(Input(outT.lane))
    val out   = Output(outT.lane)
    val fire  = Input(Bool())
    val first = Input(Bool())
  })

  // The tree: each lane cast to outType (extended by inType's signedness), then summed, wrapping at outType's width
  // (or the larger taken).
  private def fold(x: UInt, y: UInt): UInt = if (isMax) IntType.max(x, y, outT) else x + y
  private val beat = VecInit(io.in.map(IntType.cast(_, inT, outT).asUInt)).reduceTree(fold)
  private val acc  = RegInit(0.U(outT.width.W))

  io.seed match {
    case None if isMax    =>
      when(io.fire) {
        acc := Mux(io.first, beat, fold(acc, beat))
      }
    case Some(q) if isMax => // a job's first beat starts from the seed
      when(io.fire) {
        acc := fold(Mux(io.first, IntType.cast(q, outT, outT).asUInt, acc), beat)
      }
    case None             =>
      when(io.fire) {
        acc := Mux(io.first, beat, acc + beat)
      }
    case Some(q)          => // a job's first beat starts from the seed
      when(io.fire) {
        acc := Mux(io.first, IntType.cast(q, outT, outT).asUInt, acc) + beat
      }
  }

  io.out := IntType.cast(acc, outT, outT)
}

object TreeAccumulate {

  /** The folds `op` takes. */
  val Ops: Seq[String] = Seq("add", "max")
}
