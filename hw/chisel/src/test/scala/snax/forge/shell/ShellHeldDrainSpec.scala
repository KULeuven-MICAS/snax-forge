package snax.forge.shell

import java.nio.file.{Files, Path}

import scala.jdk.CollectionConverters._

import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{Emit, SvHeader}

/** `AcceleratorSpec` and `Emit --spec` on a copied unit's held seed loaded ahead and a drained output: snax-gvsoc's
  * `forge/mlp_int_v5_1_held/accelerator.json` (sum1, 8 copies, its int32 seed ahead in 4 parts; requant1's output
  * drained in [1, 1] parts at int32 and int8) and `mlp_int_v5_1_drain`'s (the seed in 1 part, the output in [4, 1]).
  * Each read with its ports' `seed_ahead` and `drain_parts`, then elaborated: the wrapper's movers as wide as the
  * streamer hjson's `num_channel` 64-bit words, the seed's two registers (`sum1_seed_next_<p>`, the parts, and
  * `sum1_seed_reg`, the copies' whole beat) and the drain's register (`requant1_out_drain_reg`, the whole beat). Then
  * the file edited to each refusal of snax-gvsoc's `snax_cfg.py`. Cancelled without the submodule.
  */
class ShellHeldDrainSpec extends AnyFlatSpec {

  private val Designs = Seq("mlp_int_v5_1_held" -> (4, Seq(1, 1)), "mlp_int_v5_1_drain" -> (1, Seq(4, 1)))

  private def fixture(design: String): RtlFixtures.Fixture = {
    val f = RtlFixtures.Fixture(design, RtlFixtures.dir.resolve(design))
    if (!Files.isRegularFile(RtlFixtures.forge.resolve(design).resolve("accelerator.json")))
      cancel(s"$design is not in gvsoc/snax-gvsoc/forge: is the submodule checked out?")
    f
  }

  private def file(design: String): ujson.Value = ujson.read(Files.readString(fixture(design).file("accelerator.json")))

  private def unit(d: ujson.Value, name: String): ujson.Value =
    d("accelerators")(0)("groups")(0)("units").arr.find(_("name").str == name).get

  private def refused(d: ujson.Value, why: String): Unit = {
    val e = intercept[IllegalArgumentException](AcceleratorSpec.parse(ujson.write(d)))
    assert(e.getMessage.contains(why), e.getMessage)
  }

  /** The registers `reg [n:0] name` declared in `file`, by name. */
  private def registers(file: Path): Map[String, Int] = {
    val Reg = raw"\s*reg\s+\[(\d+):0\]\s+(\w+);.*".r
    Files.readAllLines(file).asScala.collect { case Reg(w, n) => n -> (w.toInt + 1) }.toMap
  }

  behavior of "a copied unit's held seed ahead and drained output"

  for ((design, (seedParts, drainParts)) <- Designs) {
    it should s"read $design's seed_ahead and drain_parts" in {
      val spec = fixture(design).spec
      val sum  = spec.unit("sum1"); val rq = spec.unit("requant1")
      assert(sum.copies == Seq(8) && sum.seedParts == seedParts  && sum.seedAhead)
      assert(rq.copies == Seq(8)  && rq.drainParts == drainParts && rq.port("out").dtypes == Seq("int32", "int8"))
    }

    it should s"elaborate $design with the movers' widths, the seed's two registers and the drain's" in {
      val f     = fixture(design)
      val out   = Files.createTempDirectory(s"emit-$design")
      val done  = Emit.emitSpec(f.file("accelerator.json"), out)
      val sv    = out.resolve("sv")
      val got   = SvHeader.ports(sv.resolve(s"${done.top}.sv"), done.top)
      val want  = f.numCh("data_writer_params").zipWithIndex.map { case (n, k) =>
        (s"acc2stream_${k}_data_o", "output", n * 64)
      } ++ f.numCh("data_reader_params").zipWithIndex.map { case (n, k) =>
        (s"stream2acc_${k}_data_i", "input", n * 64)
      }
      assert(want.toSet.subsetOf(got), s"only the hjson: ${want.toSet -- got}")
      // NB (D237): the writer moves the widest type's words / P_0, the register keeps the copies' whole beat
      assert(f.numCh("data_writer_params") == Seq(4 / drainParts.head))
      val regs  = Files.list(sv).iterator.asScala.toSeq.map(registers).reduce(_ ++ _)
      assert(regs.get("requant1_out_drain_reg").contains(256), s"$regs")
      assert(regs.get("sum1_seed_reg").contains(256), s"$regs")
      val parts = (0 until seedParts).map(p => regs.get(s"sum1_seed_next_$p"))
      assert(parts.forall(_.contains(256 / seedParts)), s"sum1_seed_next_<p>: $parts")
    }
  }

  it should "refuse seed_ahead without seed_parts, as snax_cfg.py does" in {
    val d = file("mlp_int_v5_1_drain")
    unit(d, "sum1")("ports")("seed").obj.remove("seed_parts")
    refused(d, "port seed: seed_ahead on a seed not held; give it seed_parts")
  }

  it should "refuse drain_parts on an input and one count not per type" in {
    val in = file("mlp_int_v5_1_drain")
    unit(in, "requant1")("ports")("a")("drain_parts") = ujson.Arr(1)
    refused(in, "gen.drain: unit requant1: port a: only an output is drained")
    val one = file("mlp_int_v5_1_drain")
    unit(one, "requant1")("ports")("out")("drain_parts") = ujson.Arr(4)
    refused(one, "gen.drain: unit requant1: port out: drain_parts List(4): one per type, 2")
  }

  it should "refuse parts that do not split the widest beat or give a narrower type the wrong count" in {
    val uneven = file("mlp_int_v5_1_drain")
    unit(uneven, "requant1")("ports")("out")("drain_parts") = ujson.Arr(3, 1)
    refused(uneven, "its widest beat of 4 64-bit words in 3 parts; its parts must split its words")
    val narrow = file("mlp_int_v5_1_drain")
    unit(narrow, "requant1")("ports")("out")("drain_parts") = ujson.Arr(2, 2)
    refused(narrow, "its int8 beat of 1 words in 2 parts of 2; give ceil(1 / 2) parts")
  }
}
