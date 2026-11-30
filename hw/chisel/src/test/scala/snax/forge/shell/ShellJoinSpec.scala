package snax.forge.shell

import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, IntType, LaneBits, Rand, Seeds, Sink, Source}
import snax.forge.ctrl.{GroupModel, Link, UnitDesc}

/** Two links into one unit through `<tag>_shell_wrapper`, gesummv's one group with a plain add for its axpby (no CSR
  * scalar): x forked to two SimdLanes muls (A's row and B's, W lanes of int8, int16 or int32, one 64-bit word a beat),
  * each on a wire into a TreeAccumulate (int32, T its JOB_BEATS), both sums into the add's a and b over a link each of
  * depth 0 or 1 at random, its one int32 lane packed two to a word (d_out 2, as gesummv_v4's). The model: row i's
  * result Σ_t Σ_l A(i, t, l) · x(t, l) + Σ_t Σ_l B(i, t, l) · x(t, l), wrapping at int32, two to a word (low first, a
  * run's last word short, zero above). Per seed of `Seeds`: runs back to back on one wrapper, each M rows (JOBS, one
  * run in eight after the first the empty run) of T beats, both JOB_BEATS T, written as `main.c` does, then START,
  * STATUS polled to 0 and BUSY_COUNTER read; random data, streamer gaps and output stalls (none on a seed's first
  * wrapper). Every reader's beats taken and the outputs are checked; the counter is `GroupModel`'s busy cycles for the
  * run when nothing gaps or stalls, at least those otherwise, and 0 for the empty run.
  */
class ShellJoinSpec extends AnyFlatSpec with ForgeTester {

  private val Runs = 4

  /** The accelerator: inputs mul_a.a, x (mul_a.b and mul_b.b, forked) and mul_b.a, output add.out; the sums' links of
    * depth `depths`.
    */
  private def spec(t: IntType, lanes: Int, depths: Seq[Int]): AcceleratorSpec = {
    def csr(n: String, access: String, offset: Int, width: Int)                                               =
      ujson.Obj("name" -> n, "access" -> access, "offset" -> offset, "width" -> width)
    def port(name: String, at: String, dir: String, dtype: String, lanes: Int, extra: (String, ujson.Value)*) =
      name -> ujson.Obj.from(
        Seq[(String, ujson.Value)]("port" -> at, "dir" -> dir, "dtype" -> dtype, "lanes" -> lanes) ++ extra
      )
    def timing(l: Int) = ujson.Obj("latency" -> l, "ii" -> 1, "span" -> 1)
    def mul(n: String)                                        =
      ujson.Obj(
        "name"     -> n,
        "brm"      -> "simd",
        "datapath" -> "SimdLanes",
        "ports"    -> ujson.Obj(
          port("a", "a", "in", t.name, lanes),
          port("b", "b", "in", t.name, lanes),
          port("out", "out", "out", "int32", lanes)
        ),
        "opType"   -> "int32",
        "params"   -> ujson.Obj("op" -> "mul"),
        "timing"   -> timing(0),
        "csrs"     -> ujson.Arr()
      )
    def sum(n: String, offset: Int)                           =
      ujson.Obj(
        "name"     -> n,
        "brm"      -> "accumulate",
        "datapath" -> "TreeAccumulate",
        "ports"    -> ujson.Obj(port("a", "in", "in", "int32", lanes), port("out", "out", "out", "int32", 1)),
        "params"   -> ujson.Obj("op" -> "add"),
        "timing"   -> timing(1),
        "csrs"     -> ujson.Arr(csr("JOB_BEATS", "rw", offset, 32))
      )
    val add                                                   = ujson.Obj(
      "name"     -> "add",
      "brm"      -> "simd",
      "datapath" -> "SimdLanes",
      "ports"    -> ujson.Obj(
        port("a", "a", "in", "int32", 1),
        port("b", "b", "in", "int32", 1),
        port("out", "out", "out", "int32", 1, "d_out" -> 2)
      ),
      "opType"   -> "int32",
      "params"   -> ujson.Obj("op" -> "add"),
      "timing"   -> timing(0),
      "csrs"     -> ujson.Arr()
    )
    def link(n: String, from: String, to: String, depth: Int) =
      ujson.Obj("name" -> n, "from" -> from, "to" -> to, "depth" -> depth)
    val group                                                 = ujson.Obj(
      "name"  -> "join",
      "csrs"  -> ujson.Arr(
        csr("START", "rw", 0, 1),
        csr("JOBS", "rw", 1, 32),
        csr("STATUS", "ro", 4, 2),
        csr("BUSY_COUNTER", "ro", 5, 32)
      ),
      "units" -> ujson.Arr(mul("mul_a"), sum("sum_a", 2), mul("mul_b"), sum("sum_b", 3), add),
      "links" -> ujson.Arr(
        link("a_prod", "mul_a.out", "sum_a.a", 0),
        link("b_prod", "mul_b.out", "sum_b.a", 0),
        link("a_sum", "sum_a.out", "add.a", depths(0)),
        link("b_sum", "sum_b.out", "add.b", depths(1))
      )
    )
    AcceleratorSpec.parse(
      ujson.write(
        ujson.Obj(
          "design_point" -> "join",
          "tag"          -> "join",
          "accelerators" -> ujson.Arr(
            ujson.Obj(
              "name"    -> "join",
              "inputs"  -> ujson.Arr("mul_a.a", ujson.Arr("mul_a.b", "mul_b.b"), "mul_b.a"),
              "outputs" -> ujson.Arr("add.out"),
              "groups"  -> ujson.Arr(group)
            )
          )
        )
      )
    )
  }

  /** The group's busy cycles for a run of `jobs` rows of `t` beats with every input there and the output ready:
    * `GroupModel`'s, from the start to the run's last result.
    */
  private def ideal(depths: Seq[Int], jobs: Int, t: Int): Long = {
    def unit(n: String, l: Int, ins: Int, ft: Int, linked: Seq[Int] = Nil) = UnitDesc(n, l, 1, 1, ins, Some(ft), linked)
    val units = Seq(
      unit("mul_a", 0, 2, 1),
      unit("sum_a", 1, 0, t, Seq(0)),
      unit("mul_b", 0, 2, 1),
      unit("sum_b", 1, 0, t, Seq(0)),
      unit("add", 0, 0, 1, Seq(0, 1))
    )
    val links = Seq(Link(0, 1, 0, 0), Link(2, 3, 0, 0), Link(1, 4, 0, depths(0)), Link(3, 4, 1, depths(1)))
    val model = new GroupModel(units, links, Seq(Seq(0, 2)))
    assert(model.start(Seq(jobs.toLong), units.map(_.fixedT.get.toLong)) == "taken")
    var busy  = 0L
    var end   = false
    while (!end) model.step(units.map(_ => true), Seq(true), Nil).foreach { s => busy += 1; end = s.end }
    busy
  }

  /** One wrapper's runs; `smooth`, no gap and no stall. */
  private def run(r: Rand, smooth: Boolean): Unit = {
    val t            = IntType(r.pick(Seq("int8", "int16", "int32")))
    val lanes        = 64 / t.width
    val depths       = Seq.fill(2)(r.between(0, 1))
    val (gap, stall) = if (smooth) (0.0, 0.0) else (r.probability(), r.probability())
    // Per run its rows M (JOBS) and beats T; A, B and x of each, x's T beats read again for every row
    val shape        = Seq.tabulate(Runs)(i => (if (i > 0 && r.chance(0.125)) 0 else r.between(1, 6), r.between(1, 4)))
    val as, bs       = shape.map { case (m, k) => Seq.fill(m * k, lanes)(r.word(t.width)) }
    val xs           = shape.map { case (_, k) => Seq.fill(k, lanes)(r.word(t.width)) }
    val clue0        = s"${t.name}, $lanes lanes, depths $depths, gap $gap, stall $stall, runs $shape"
    test(new ShellHarness(spec(t, lanes, depths))) { dut =>
      assert(dut.io.readers == Seq(64, 64, 64) && dut.io.writers == Seq(64), s"$clue0: the streamer's widths")
      def words(rows: Seq[Seq[Seq[BigInt]]]) = rows.flatten.map(LaneBits.pack(_, t.width))
      val xWords = shape.zip(xs).flatMap { case ((m, _), x) => Seq.fill(m)(x).flatten.map(LaneBits.pack(_, t.width)) }
      val d      = new ShellDriver(
        dut,
        Seq(Source.random(words(as), gap, r), Source.random(xWords, gap, r), Source.random(words(bs), gap, r)),
        Seq(Sink.random(stall, r))
      )
      for (((m, k), i) <- shape.zipWithIndex) {
        val clue    = s"$clue0, run $i"
        d.write(dut.csr("JOBS"), m)
        d.write(dut.csr("SUM_A_JOB_BEATS"), k)
        d.write(dut.csr("SUM_B_JOB_BEATS"), k)
        d.write(dut.csr("START"), 1)
        while ((d.read(dut.csr("STATUS")) & 1) != 0) {}
        val counter = d.read(dut.csr("BUSY_COUNTER"))
        if (m == 0) assert(counter == 0, s"$clue: the empty run's counter")
        else if (gap == 0 && stall == 0) assert(counter == ideal(depths, m, k), s"$clue: the counter")
        else assert(counter >= ideal(depths, m, k), s"$clue: the counter $counter below the run's own cycles")
        assert(d.read(dut.csr("STATUS")) == 2, s"$clue: STATUS after the run")
      }
      val want = shape.indices.flatMap { i =>
        val (m, k)                     = shape(i)
        def dot(row: Seq[Seq[BigInt]]) =
          row
            .zip(xs(i))
            .map { case (p, q) =>
              p.zip(q).map { case (u, v) => LaneBits.signed(u, t.width) * LaneBits.signed(v, t.width) }.sum
            }
            .sum
        val ys                         = (0 until m).map(j =>
          (dot(as(i).slice(j * k, j * k + k)) + dot(bs(i).slice(j * k, j * k + k))) &
            LaneBits.mask(32)
        )
        ys.grouped(2).map(_.zipWithIndex.map { case (y, h) => y << (32 * h) }.sum).toSeq
      }
      val beats = shape.map { case (m, k) => m * k }.sum
      assert(d.taken == Seq(beats, beats, beats), s"$clue0: beats taken ${d.taken}")
      assert(
        d.outputs(0) == want,
        s"$clue0: words ${d.outputs(0).map(_.toString(16))}, want ${want.map(_.toString(16))}"
      )
    }
  }

  behavior of "two links into one unit in the shell"

  for (seed <- Seeds())
    it should s"give both rows' sums added, row by row, through the wrapper (seed $seed)" in Seeds.run(seed) { r =>
      for (i <- 0 until 4) run(r, smooth = i == 0)
    }
}
