"""Portable session checks. No benchmark results are synthesized."""
import json, sys, os, time, platform, statistics, math
from pathlib import Path
def require(ok,msg):
    if not ok: raise SystemExit("STOP: "+str(msg))
def load(p):
    require(p.is_file(),f"missing {p}")
    return json.loads(p.read_text())
def hardware():
    import b5_server_ubuntu_suite as b
    require(platform.system()=="Linux" and platform.machine()=="x86_64","Ubuntu x86_64 required")
    print(b._linux_os_info())
    require("Ubuntu" in b._linux_os_info()["pretty_name"],"Use Ubuntu Live")
    t=b.ec.discover_cpu_topology()
    print(t)
    ids=t["physical_core_logical_ids"]
    require(len(set(ids))==8 and len(t["p_core_logical_ids"])==4 and set(ids)<=os.sched_getaffinity(0),"expected accessible 4P+4E")
    require(b.torch.get_num_threads()>1,"need multi-threaded single-stream")
    print("Single stream threads",b.torch.get_num_threads())
    sources=[p for p in Path("/sys/class/power_supply").glob("*") if (p/"type").read_text().strip()=="Mains"]
    if sources: require(any((p/"online").read_text().strip()=="1" for p in sources),"connect AC")
    else: print("Confirm AC manually. No Mains device.")
    meter=b.LinuxRapl()
    a=meter.read_point()
    time.sleep(1)
    z=meter.read_point()
    power=meter.delta_joules(a,z)["pkg_watts"]
    require(z[0]!=a[0] and 0<power<200,"RAPL counter failed")
    print("RAPL readable, plausible delta. PP0 present",bool(meter.pp0_energy))
def check_single(reference=False):
    s=load(Path("pi5_results/b5_ubuntu_single.json"))
    partial=load(Path("pi5_results/single.partial.json"))
    require(partial["boot"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip(),"new boot, archive and restart")
    require(s["idle"]["pass_lt_5pct"] and s["idle"]["total_mean_pkg_w"]>0,"idle failed")
    rows={k:v for k,v in s.items() if isinstance(v,dict) and "trials" in v}
    failed=[]
    for k,v in rows.items():
        if len(v["trials"])!=3 or not v["pass_3pct_gate"] or v["presoak"]["soak_s"]<35 or any(t["duration_s"]<30 or t["dyn_j_per_frame"]<=0 for t in v["trials"]):failed.append(k)
    print("Single workloads",len(rows),"/16. Flagged:",failed)
    base="yolov8n_full_jpeg_plus_nms"
    require(base in rows and base not in failed,"reference gate failed")
    if reference:return
    require(len(rows)==16 and not failed,"keep all attempts. Review failed or missing workloads")
    require(rows["yolov8n_learned_ae_d1_server"]["verified_dets"]>0,"AE empty")
def check_fine():
    d=load(Path("pi5_results/b5_ubuntu_multicam_fine.json"))
    require(d["idle_pkg_w"]>0 and d["duration_s"]>=30,"bad fine protocol")
    for p,k in [('W4_Pcores',24),('W8_4P4E',32)]:
        for m in ["full_jpeg","sfp_6bpc_zstd"]:
            rows=[r for r in d["rows"] if r["profile"]==p and r["mode"]==m]
            require(rows and rows[0]["K_cameras"]==k,(p,m,"missing anchor"))
            for r in rows:
                require(len(r["trials"])==3 and all(t["completed_frames"]>0 and t["dyn_j_per_frame"]>0 and 30<=t["wall_s"]<=60 for t in r["trials"]),"bad multi trials")
            ok=[r["K_cameras"] for r in rows if r["sla_500ms_drop_pct"]==0]
            print(p,m,"zero-drop tested K",ok,"last probed",rows[-1]["K_cameras"])
            if not ok: print("REVIEW: no passing point in this sweep")
def check_pi(which):
    out=Path("pi5_results_from_pi")
    if which in ("tls","pi"):
        d=load(out/"b4_pi5_hil_tls_compare.json")
        require(len(d["paired_sessions"])>=3 and d["reps_per_session"]==30,"incomplete TLS")
        for r in d["paired_sessions"]:
            require(r["tls13"]["tls_handshake_ms"]>0,"missing TLS")
            for typ in ["plain","tls13"]:
                paths=r[typ]["paths"]
                require(len(paths)==5 and all(len(v["samples_ms"])==30 and min(v["samples_ms"])>0 for v in paths.values()),"short path")
        print("TLS pairs OK")
    if which in ("blackout","pi"):
        d=load(out/"b4_pi5_blackout_netem_blackout.json")
        for key in ["fifo_bufferbloat","lifo_fresh"]:
            v=d[key]
            require(len(v["events"])==2 and all(e["dropped"]>0 and abs(e["actual_s"]-3)<.3 for e in v["events"]) and sum(t>2000 for t in v["tx_samples_ms"])>=2,"outage failed")
            print(key,v["events"],"frames",v["frames_delivered"])
    for profile in ["stock","throttled"]:
        if which in (profile,"pi"):
            d=load(out/f"b4_pi5_energy_patch_{profile}.json")
            require(d["profile"]==profile and d["idle_power_w"]>0 and d["ae_pkt_kib"]>0,"incorrect profile")
            for name in ["sfp_6bpc_zstd_anchor","learned_ae_d1_trained","jpeg_q85"]:
                trials=d[name]["trials"]
                require(len(trials)==3 and all(t["duration_s"]>=30 and t["samples"]>=100 and t["dyn_j_per_frame"]>0 for t in trials),"bad PMIC")
            print(profile,"PMIC OK")
def pi_hw():
    import b4_pi5_suite as b
    require(b.read_pi_pmic_watts()>0 and b.read_pi_temp_c()>0,"check PMIC and vcgencmd")
    b.torch.set_grad_enabled(False)
    im,_=b.ec.load_benchmark_image(b.REPO)
    net=b.YOLO(str(b.REPO/"yolov8n.pt")).model.eval()
    net.fuse()
    info=b.ec.discover_ultralytics_split(net)
    codecs,stats=b.load_trained_ae_codecs(b.REPO,depth=1,ratio=.5,objective="task",device="cpu")
    lb,_=b.ec.letterbox_image(im,new_shape=640,stride=32,auto=False)
    bb=b.ec.run_ultralytics_backbone(net,b.ec.bgr_to_model_tensor(lb),info)
    for l,x in bb.items():
        mu,sd=stats[l]
        require(b.torch.isfinite(codecs[l].encode((x-mu)/sd)).all(),"AE failed")
    print("Pi model, AE, PMIC OK")
if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="models":
        import b5_server_ubuntu_suite as b
        b.run_gate_and_single(True,check_only=True)
    elif mode=="pool":
        import b5_server_ubuntu_suite as b
        ids=b.ec.discover_cpu_topology()["physical_core_logical_ids"]
        b.run_multicam_profile("startup only",ids,"full_jpeg",b"",[])
        print("Eight pinned workers initialized and exited")
    elif mode=="hw": hardware()
    elif mode=="pi-hw": pi_hw()
    elif mode=="ref": check_single(True)
    elif mode=="single":check_single()
    elif mode=="fine":check_fine()
    elif mode in ["pi","tls","blackout","stock","throttled"]:check_pi(mode)
    else:raise SystemExit("Unknown check")

