package snax.forge.shell

import java.nio.file.Files

import org.scalatest.flatspec.AnyFlatSpec

/** `AcceleratorSpec` on copies (D217): snax-gvsoc's `forge/matmul_v4/accelerator.json` (the inner array, `mul` and
  * `sum` at 8 × 8 copies) and `matmul_v3`'s (the outer array) read with each unit's levels and each port's beat map;
  * then the file edited to each refusal of snax-forge's `Unit` and snax-gvsoc's `snax_cfg.py`, in their words: a
  * missing beat map, one of the wrong length or on a unit without copies (`gen.beat ... needs a beat map`), an output
  * shared by copies, a beat with a gap, a group not copied alike (`gen.group`) and a halo on a copied unit
  * (`gen.halo`). Cancelled without the submodule.
  */
class CopiesSpecRefusalSpec extends AnyFlatSpec {

  private def file(design: String): ujson.Value = {
    val f = RtlFixtures.forge.resolve(design).resolve("accelerator.json")
    if (!Files.isRegularFile(f)) cancel(s"$f is not there: is gvsoc/snax-gvsoc checked out?")
    ujson.read(Files.readString(f))
  }

  private def unit(d: ujson.Value, k: Int): ujson.Value = d("accelerators")(0)("groups")(0)("units")(k)

  private def refused(d: ujson.Value, why: String): Unit = {
    val e = intercept[IllegalArgumentException](AcceleratorSpec.parse(ujson.write(d)))
    assert(e.getMessage.contains(why), e.getMessage)
  }

  behavior of "AcceleratorSpec on copied units"

  it should "read the arrays' copy levels and beat maps" in {
    val v4  = AcceleratorSpec.parse(ujson.write(file("matmul_v4")))
    val mul = v4.unit("mul")
    assert(mul.copies == Seq(8, 8) && mul.nbCopies == 64)
    assert(mul.port("b").beat.contains((Seq(0, 1), 8)))
    assert(mul.port("b").positions(mul.copies).take(10) == Seq(0, 8, 16, 24, 32, 40, 48, 56, 1, 9))
    assert(v4.unit("sum").port("out").elements(Seq(8, 8)) == 64)
    val mac = AcceleratorSpec.parse(ujson.write(file("matmul_v3"))).unit("mac")
    assert(mac.copies == Seq(8) && mac.port("a").beat.contains((Seq(1), 0)) && mac.port("a").elements(Seq(8)) == 8)
  }

  it should "refuse a beat map that is missing, of the wrong length or on a unit without copies" in {
    val missing = file("matmul_v4")
    unit(missing, 0)("ports")("a").obj.remove("beat")
    refused(missing, "gen.beat: unit mul: port a needs a beat map with one stride per copy level ([8, 8])")
    val short   = file("matmul_v4")
    unit(short, 0)("ports")("a")("beat")("copies") = ujson.Arr(8)
    refused(short, "gen.beat: unit mul: port a needs a beat map with one stride per copy level ([8, 8])")
    val none = file("matmul_v4")
    unit(none, 0).obj.remove("copies")
    refused(none, "gen.beat: unit mul: port a needs a beat map with one stride per copy level ([])")
  }

  it should "refuse an output shared by copies and a beat with a gap" in {
    val shared = file("matmul_v4")
    unit(shared, 1)("ports")("out")("beat")("copies") = ujson.Arr(8, 0)
    refused(
      shared,
      "gen.beat: unit sum: output out is shared by copies [8, 8] (beat ((8, 0), 0)); each copy writes its own " +
        "elements, so its memlet must use every copy variable"
    )
    val gap = file("matmul_v4")
    unit(gap, 0)("ports")("a")("beat")("copies") = ujson.Arr(16, 0)
    refused(gap, "gen.beat: unit mul: port a's beat map ((16, 0), 1) leaves gaps in the beat; each position takes one")
  }

  it should "refuse a group not copied alike" in {
    val d = file("matmul_v4")
    unit(d, 1)("copies") = ujson.Arr(64)
    for ((_, p) <- unit(d, 1)("ports").obj) p("beat")("copies") = ujson.Arr(p("beat")("copies")(1))
    refused(
      d,
      "gen.group: group matmul's units are copied {'mul': [8, 8], 'sum': [64]}; the units of a group are copied alike"
    )
  }

  it should "refuse a halo on a copied unit" in {
    val d = file("blur_rows_v1_w1")
    val u = unit(d, 0)
    u("copies") = ujson.Arr(2)
    for ((_, p) <- u("ports").obj) p("beat") = ujson.Obj("copies" -> ujson.Arr(1), "lane" -> 2)
    refused(
      d,
      "gen.halo: group rowblur's halo Y: unit rowblur has copies [2]; a halo on a copied unit is not modelled yet: " +
        "make the spatial maps around its lanes temporal (interchange_map), or drop the halo (unhalo_read)"
    )
  }
}
