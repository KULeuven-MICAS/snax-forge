package snax.forge.shell

import chisel3._
import chisel3.util.MixedVec

import snax.forge.ctrl.{ForkLink, GroupCtrl, GroupCtrlIO, GroupDesc, HaloDesc, Link, UnitDesc}

/** `<tag>_ctrl`: the groups' control units (`GroupCtrl`, `<tag>_<group>_ctrl`), one per group of `accelerator.json`,
  * each generated from its group's description (`AccCtrl.desc`). Per group from `<tag>_csr` its start, a bare strobe,
  * and its settings, JOBS and each JOB_BEATS as wires read live through the run; its busy and done pulse back
  * (`<tag>_csr` keeps STATUS, its `<tag>_peripherals` BUSY_COUNTER), its pins; the valids and readies of its units'
  * outer ports (the wrapper splits each Decoupled port: data to `<tag>_datapath`, handshake here), in the streamer's
  * order; each unit's and buffer's enables to `<tag>_datapath`.
  */
class AccCtrl(spec: AcceleratorSpec) extends Module {
  override def desiredName: String = s"${spec.tag}_ctrl"

  private val descs = spec.groups.map(AccCtrl.desc(spec, _))

  val io = IO(new Bundle {
    val groups = MixedVec(descs.map(d => new GroupCtrlIO(d, spec.jobWidth)))
  })

  for ((d, i) <- descs.zipWithIndex) {
    val ctrl = Module(new GroupCtrl(d, spec.tag, spec.jobWidth))
    io.groups(i) <> ctrl.io
  }
}

object AccCtrl {

  /** A group's description (CONTRACTS, "Accelerator RTL spec"): per unit, in the file's order, its L, II and span, its
    * outer inputs (a forked one's on each of its units), its T when fixed (`params.T`, or 1 without a JOB_BEATS) and
    * its inputs no outer port takes, its bank's rows, its held inputs, whether its seed is carried, whether it holds
    * without a bank (its HOLD_BEATS), its held seed's parts and whether it is loaded ahead, and its drained outer
    * output's most parts (its widest type's); per link its ends by unit index, the `to` port's position among its
    * unit's inputs (in port order), its depth and whether it is held (into a held port); per fork of the group its
    * units by index (a fork link's port's not among them), and per fork link its fork, its port's unit and position,
    * its depth; per halo its unit, its first tap's place among the unit's outer inputs (None when a link feeds it) and
    * its H, its later taps no input of the unit's description.
    */
  def desc(spec: AcceleratorSpec, g: AcceleratorSpec.GroupSpec): GroupDesc = {
    def at(unit: String) = g.units.indexWhere(_.name == unit)
    val forks = spec.forks.filter(_.exists(p => at(p._1) >= 0))
    val taps  = g.halos.flatMap(_.taps.tail).toSet // windows of the first tap's beats: no input of the rule's
    GroupDesc(
      g.name,
      g.units.map { u =>
        val outer = spec.ins(u.name).map(_._2)
        UnitDesc(
          u.name,
          u.latency,
          u.ii,
          u.span,
          outer.size,
          u.fixedT,
          u.inPorts.indices.filterNot(j => outer.contains(u.inPorts(j)) || taps(u.name -> u.inPorts(j))),
          outer.lastOption.contains("seed"), // a fold's seed, its last outer input
          u.rows,
          outer.indices.filter(j => u.port(outer(j)).hold),
          outer.exists(p => u.port(p).carry),
          u.holdBeats,
          if (outer.lastOption.contains("seed")) u.port("seed").seedParts else 0,
          outer.lastOption.contains("seed") && u.port("seed").seedAhead,
          if (spec.outs(u.name).nonEmpty) u.drainParts.headOption.getOrElse(0) else 0
        )
      },
      g.links.map { l =>
        val to = at(l.to._1)
        val j  = if (to < 0) -1 else g.units(to).inPorts.indexOf(l.to._2)
        Link(at(l.from._1), to, j, l.depth, to >= 0 && g.units(to).port(l.to._2).hold)
      },
      forks.map(_.filterNot(spec.buffered).map(p => at(p._1)).filter(_ >= 0)),
      g.forkLinks.map { f =>
        val to = at(f.to._1)
        ForkLink(forks.indexWhere(_.contains(f.to)), to, g.units(to).inPorts.indexOf(f.to._2), f.depth)
      },
      g.halos.map { h =>
        val (u, p) = h.taps.head
        HaloDesc(at(u), Some(spec.ins(u).map(_._2).indexOf(p)).filter(_ >= 0), spec.held(h))
      }
    )
  }
}
