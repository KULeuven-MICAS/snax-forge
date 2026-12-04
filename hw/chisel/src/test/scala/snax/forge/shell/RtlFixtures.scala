package snax.forge.shell

import java.nio.file.{Files, Path}

import scala.jdk.CollectionConverters._

import org.scalatest.exceptions.TestCanceledException

import snax.forge.RepoPaths

/** The fixtures of the shell specs, one folder each in `hw/chisel/src/test/resources/rtl/<design>/`: for a design of
  * one accelerator task, `vectors.json` (`driven`; matvec_acc_v2's two groups have none: `TwoGroupsSpec` drives each),
  * written by the Python side (`snax_forge/gen/rtl.py`'s `write_fixture`, checked byte for byte by
  * `tests/gen/test_rtl.py`). Its `accelerator.json` and streamer hjsons (`<tag>_streamer_<set>.hjson`) are snax-gvsoc's
  * `forge/<design>/` (gen-gvsoc's bytes), read from the submodule; a design that `forge/` does not hold (vsum_v1,
  * vsum_v1_1_1, dot_v1_2) keeps the two in its folder. A spec that needs a `forge/` file the submodule does not have is
  * cancelled.
  */
object RtlFixtures {

  val dir: Path = RepoPaths.root.resolve("hw/chisel/src/test/resources/rtl")

  /** snax-gvsoc's `forge/`, in the submodule. */
  val forge: Path = RepoPaths.root.resolve("gvsoc/snax-gvsoc/forge")

  /** A port's stream: `values` in its streamer's order; an output's `pads`, the places in `values` that are no element
    * of its container (a pad copy's write into a tail's padding), which no spec checks.
    */
  case class Port(port: String, array: String, lanes: Int, beats: Int, values: Seq[BigInt], pads: Set[Int] = Set.empty)
  case class Task(name: String, csrs: Seq[(String, Long)], firings: Int, counter: Long)

  case class Fixture(name: String, folder: Path) {

    /** The file `n`: in the fixture's folder, else its `forge/` twin's. */
    def file(n: String): Path = {
      val there = forge.resolve(name).resolve(n)
      if (Files.isRegularFile(folder.resolve(n))) folder.resolve(n)
      else if (Files.isRegularFile(there)) there
      else throw new TestCanceledException(s"$there is not there: is gvsoc/snax-gvsoc checked out?", 0)
    }

    lazy val spec: AcceleratorSpec = AcceleratorSpec.load(file("accelerator.json"))

    /** The streamer hjsons, one per set in set order: `//` comment lines, then JSON. */
    lazy val streamers: Seq[ujson.Value] = spec.sets.map(_.name).map { set =>
      ujson.read(
        Files
          .readAllLines(file(s"${spec.tag}_streamer_$set.hjson"))
          .asScala
          .filterNot(_.startsWith("//"))
          .mkString("\n")
      )
    }

    lazy val vectors: ujson.Value = ujson.read(Files.readString(folder.resolve("vectors.json")))

    lazy val ports: Seq[Port] = vectors("ports").arr.toSeq.map { p =>
      Port(
        p("port").str,
        p("array").str,
        p("lanes").num.toInt,
        p("beats").num.toInt,
        p("values").arr.toSeq.map(v => BigInt(v.num.toLong)),
        p.obj.get("pads").map(_.arr.map(_.num.toInt).toSet).getOrElse(Set.empty)
      )
    }

    lazy val tasks: Seq[Task] = vectors("tasks").arr.toSeq.map { t =>
      Task(
        t("name").str,
        t("csrs").obj.toSeq.map { case (k, v) => k -> v.num.toLong },
        t("firings").num.toInt,
        t("counter").num.toLong
      )
    }

    /** Each mover's num_ch (the hjson's `num_channel`) of a group, `data_reader_params` or `data_writer_params`, set
      * after set (the wrapper's port order).
      */
    def numCh(group: String): Seq[Int] =
      streamers.flatMap(_.obj.get(group).map(_("num_channel").arr.toSeq.map(_.num.toInt)).getOrElse(Seq.empty))
  }

  def all: Seq[Fixture] =
    Files.list(dir).iterator.asScala.filter(Files.isDirectory(_)).toSeq.sortBy(_.toString).map { f =>
      Fixture(f.getFileName.toString, f)
    }

  /** The fixtures with `vectors.json`: one group, one task. */
  def driven: Seq[Fixture] = all.filter(f => Files.isRegularFile(f.folder.resolve("vectors.json")))
}
