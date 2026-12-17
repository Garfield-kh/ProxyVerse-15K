"""h2_decide.py WIN DET.json EVID.json OUT.plan.json (h2_people, harness missing-person decision stage)
One deepseek-flash call per window (forwarder <host> only; token read at run time from <V2B_DS_TOKEN_FILE>, never printed).
DeepSeek only outputs structured actions: {"actions":[{"run","tool","target","t0","t1","evidence":[...],"why"}]}, tool in
  recover_track_local | bridge_person_gap | skip | route_other_branch. Code then enforces each tool's preconditions (guard); a failed
  precondition turns the action into skip (reason logged). DeepSeek cannot loosen them. Every call is appended to cost.jsonl
  Hard budget: stop calling when cost.jsonl >= H2_BUDGET (20)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_DS_BASE = _v2b_os.environ["V2B_DS_BASE"]
V2B_DS_TOKEN_FILE = _v2b_os.environ["V2B_DS_TOKEN_FILE"]
import sys, os, json, time, re, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); COST = HERE + "/cost.jsonl"; BUDGET = float(os.environ.get("H2_BUDGET", 20))
PIN, POUT = 2e-6, 8e-6
BASE = (V2B_DS_BASE + "/")
SYS = """你是室内白模流水线里“缺人”修复的决策器。照片里有一个人体区域 M（SAM 分割），白模里同一时段没有任何人物对应它。
规则层和看图模型（千问）已经给出证据，你只根据证据选择工具，不能自己编造证据，也不能放宽工具前提（代码会再检查一遍，不满足就当作 skip）。
可用工具：
- recover_track_local(run, target=tracklet 编号或 null)：照片里是完整真人、白模里没有这个人、也不是已有人物的重复 → 用这段照片掩码局部恢复一个新人（有 PromptHMR 结果就复用，没有就局部跟踪+HMR）。
- bridge_person_gap(run, target=已有人物 id)：同一个已有人物在缺口两端都有可靠位置，缺口 ≤1 秒，千问确认 M 能连到 P1 → 只给这个人补上缺口帧，不新建人。
- route_other_branch(run, target="seat"|"furniture"|"wall")：证据说明人其实在白模里，只是被座椅/家具/墙挡住或位置错 → 交给别的分支，这里不改。
- skip(run, target=原因)：原因用 wearer_body（拍摄者自己的手臂/腿/身体）、isolated_limb（只看到孤立肢体，没有身份锚点）、mirror_screen、deleted_downstream（上游有这个人、被下游删掉，归别的分支）、uncertain（证据不足或矛盾）。
原则：
1. “另一个人，但只有孤立手臂/腿”不生成完整人；没有连接证据就 skip。
2. 完整真人 = 千问多数票说“场景中的另一真人”，并且多数票说头和躯干可见；有任何一票说“拍摄者身体”或“镜子或屏幕中的人像”时要谨慎，除非其余证据非常一致。
3. 掩码贴着画面下沿、手臂掩码覆盖率高、只在近处出现的，多半是拍摄者身体。
4. upstream 非空表示上游流水线画过这个人、后来被删 → skip(deleted_downstream)。
5. 同一个真人可能被切成多个 run；只对证据最好的那个 run 用 recover_track_local，别的 run 同一人就 skip(uncertain) 并在 why 里写“同一人见 Mx”。
6. 证据编号格式："M1.s0.q1" 表示 M1 第 0 个采样的 Q1 回答；"M1.rule" 表示规则层事实；"M1.q2.pq3" 表示 Q2 对人物 pq3 的回答。
只输出一个 JSON 对象，不要其他文字：{"actions":[{"run":"M1","tool":"...","target":...,"t0":秒,"t1":秒,"evidence":["..."],"why":"一句中文"}]}，每个 run 恰好一个 action。"""
def spent():
    if not os.path.exists(COST): return 0.
    return sum(json.loads(l).get("yuan", 0) for l in open(COST) if l.strip())
def ds(messages, tag):
    if spent() >= BUDGET: raise RuntimeError("budget reached")
    url = BASE + open((V2B_DS_TOKEN_FILE)).read().strip() + "/v1/chat/completions"
    body = dict(model="deepseek-flash", messages=messages, max_tokens=16000, temperature=0, response_format={"type": "json_object"})
    t0 = time.time(); r = json.loads(urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=300).read())
    u = r.get("usage") or {}; pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    with open(COST, "a") as fh: fh.write(json.dumps(dict(time=(time.strftime("%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), tag=tag, model="deepseek-flash", pt=pt, ct=ct, yuan=round(pt * PIN + ct * POUT, 5), sec=round(time.time() - t0, 1))) + "\n")
    return r["choices"][0]["message"]["content"]
def votes(xs):
    v = {}
    for x in xs:
        if x: v[x] = v.get(x, 0) + 1
    return v
def summary(det, ev):
    E = {r["id"]: r for r in ev["runs"]}; out = []
    for R in det["runs"]:
        e = E.get(R["id"], {}); S = e.get("samples", [])
        out.append(dict(run=R["id"], t0=R["t0"], t1=R["t1"], dur_s=R["dur"], sam_frames=R["nf"], touches_window_edge=R["edge"], sam_score=R["score"],
                        arm_mask_cover=R["armcov"], share_frames_on_bottom_edge=R["low_edge"], max_box_height_px=R["hmax"], screen_share=R.get("screen", 0),
                        upstream=R["upstream"], existing_person_near_run=R.get("near_existing", {}), weak_fast_links=R.get("weak", 0), tracklets=R["tracklets"], bridge_candidates=R["bridge"],
                        q1_votes=votes([s["q1"] for s in S]), q3_votes=votes([s["q3"] for s in S]),
                        samples=[dict(id=f"{R['id']}.s{i}", t=s["t"], q1=s["q1"], q1_evidence=s["q1_ev"][:160], q3=s["q3"]) for i, s in enumerate(S)],
                        q2=[dict(id=f"{R['id']}.q2.{q['hid']}", person=q["hid"], answer=q["q2"], evidence=q["q2_ev"][:160]) for q in e.get("q2", [])]))
    return out
def guard(a, R, e):
    """code-enforced preconditions (r2 C: >= 3 votes for the same executable conclusion, no valid contrary vote; 'unknown' never votes)"""
    S = list({s["f"]: s for s in e.get("samples", [])}.values()); v1 = votes([s["q1"] for s in S]); v3 = votes([s["q3"] for s in S]); real = v1.get("场景中的另一真人", 0)
    contra = v1.get("拍摄者身体", 0) + v1.get("镜子或屏幕中的人像", 0) + v1.get("其他物体", 0)      # other objects also count as a contrary vote
    if a["tool"] == "recover_track_local":
        if R["upstream"]: return "upstream_has_person"
        if R.get("near_existing"): return f"existing_identity_{sorted(R['near_existing'])}"      # checker #4: may be an existing person drawn wrong -> no new id
        if real < 3: return f"q1_real_votes_{real}<3"
        if contra: return f"q1_contrary_votes_{contra}"
        if v3.get("是", 0) < 2 or v3.get("否", 0) >= v3.get("是", 0): return f"q3_head_torso_{v3}"
        if R.get("screen", 0) >= .3: return "screen"
        return None
    if a["tool"] == "bridge_person_gap":
        b = [x for x in R["bridge"] if x["hid"] == str(a.get("target"))]
        if not b: return "no_such_bridge_candidate"
        b = b[0]
        if b.get("gap_raw", b["gap"]) > 1.0 + 1e-6: return f"gap_{b['gap']}>1s"
        if R.get("screen", 0) >= .3: return "screen"
        if min(b["cov0"], b["cov1"]) < .3: return "anchor_not_on_mask"
        q2 = [q for q in e.get("q2", []) if q["hid"] == b["hid"]]
        if not q2 or q2[0]["q2"] != "可以": return "q2_not_yes"
        if contra or real < 2: return f"q1_real_{real}_contra_{contra}"
        return None
    return None
def main():
    w, DET, EV, OUT = sys.argv[1:5]; det = json.load(open(DET)); ev = json.load(open(EV)); E = {r["id"]: r for r in ev["runs"]}; RR = {r["id"]: r for r in det["runs"]}
    plan = dict(win=w, actions=[], raw=None)
    if not det["runs"]: json.dump(plan, open(OUT, "w"), ensure_ascii=False, indent=1); print(w, "no runs"); return
    msg = [{"role": "system", "content": SYS}, {"role": "user", "content": "窗口 " + w + " 的候选证据：\n" + json.dumps(summary(det, ev), ensure_ascii=False)}]
    raw = None
    for k in range(2):
        try:
            raw = ds(msg, w); j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0)); acts = j["actions"]; break
        except Exception as ex:
            acts = None; plan.setdefault("errors", []).append(repr(ex)[:200])
    plan["raw"] = raw
    if acts is None: acts = [dict(run=r, tool="skip", target="decider_error") for r in RR]
    seen = set()
    for a in acts:
        r = a.get("run")
        if r not in RR or r in seen: continue
        seen.add(r); a = dict(a); a["ds_tool"] = a.get("tool")
        if a.get("tool") not in ("recover_track_local", "bridge_person_gap", "skip", "route_other_branch"): a["tool"] = "skip"; a["guard"] = "illegal_tool"
        g = guard(a, RR[r], E.get(r, {}))
        if g: a["guard"] = g; a["tool"] = "skip"
        plan["actions"].append(a)
    for r in RR:
        if r not in seen: plan["actions"].append(dict(run=r, tool="skip", ds_tool=None, guard="no_action_from_decider"))
    json.dump(plan, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(w, [(a["run"], a.get("ds_tool"), a["tool"], a.get("target"), a.get("guard")) for a in plan["actions"]], "spent", round(spent(), 4), flush=True)
if __name__ == "__main__": main()
