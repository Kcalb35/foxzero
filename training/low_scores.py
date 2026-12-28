from pathlib import Path
import json
import numpy as np

root = Path("docs")
rows = [json.loads(line) for line in (root/"data/phase5b/phase5b-low.jsonl").read_text().splitlines()]
colors = "黄蓝绿橙紫白"
def mark(x):
    if x=="Green":
        return "绿"
    k,v=next(iter(x.items()))
    if k=="Yellow":
        return f"黄{[3,6,5,0,2,1,0,5,1,0,2,4,0,3,4,6][v]}({v//4+1},{v%4+1})"
    return {"Blue":"蓝","Orange":"橙","Purple":"紫"}[k]+str(v)

def action(x):
    if x=="RollAgain":
        return "重掷"
    if x=="Finish":
        return "结束"
    if "Fill" in x:
        return "奖励→"+mark(x["Fill"])
    i,m=x["Take"]
    return colors[i]+"→"+mark(m)

def delta(d):
    h=1.96*d.std(ddof=1)/np.sqrt(len(d))
    return f"{d.mean():+.2f} [{d.mean()-h:+.2f}, {d.mean()+h:+.2f}]"

def track(r):
    lines=["|步|轮次|骰面|重掷/额外|实际动作|同局面 0-Roll 首选|估值 实际/首选|动作后分区|",
           "|---:|---|---|---|---|---|---:|---|"]
    for t in r["steps"]:
        s=t["state"]
        dice="".join(str(v) if v else "–" for v in s["dice"])
        phase=str(s["round"])+("被" if s["passive"] else "主")
        if s["phase"]=="Extras":phase+="加"
        alt="同左" if t["action"]==t["zero"] else "**"+action(t["zero"])+"**"
        points="/".join(map(str,t["after"]))
        lines.append(f'|{t["n"]}|{phase}|{dice}|{s["rerolls"]}/{s["extras"]}|{action(t["action"])}|{alt}|{t["q"]:.1f}/{t["max"]:.1f}|{points}|')
    return "\n".join(lines)

out=["""# 两局低分复盘 · V74

读取原始 [1 秒档](data/phase5b/phase5b-1000ms.csv) 和 [0-Roll](data/phase5b/phase5b-zero.csv) 的动作索引，逐步检查合法性、决策数、分歧数与终分。共复现 175 步决策。时间预算下每步原始估值未保存，下文的 1-Roll 估值均为重算。未调用保留测试集。

**读表方法**　两条路线分叉后，步号不可直接对齐。先看 1-Roll 实际轨迹上同一局面的 0-Roll 建议，再看独立的 0-Roll 实战轨迹。骰面依次为黄、蓝、绿、橙、紫、白，含已锁定的骰子。黄区括号为从 1 开始的行、列。分区依次为黄、蓝、绿、橙、紫、狐狸。估值为 V74 的 0-Roll 对两个动作的预测终分。动作后分区只含已到手的分数。

对每个分歧点，固定此前真实历史，分别执行原选和替代动作，其后统一用 0-Roll，按轮次、阶段、掷骰次数和颜色对齐随机数。原局分差用于追踪实际损失。另换 2,048 组未来骰面估算条件均值差和配对 95% 区间。五次 1 秒重算均选回记录动作。两局按极低终分挑选，不能据此估算总体风险。"""]
for seed in (9000056,9000115):
    data=[r for r in rows if r["seed"]==seed]
    one,zero=[next(r for r in data if r.get("mode")==m) for m in ("1000ms","zero")]
    out.append(f'## {seed} · {sum(one["score"])} 分与 {sum(zero["score"])} 分')
    out.append("|路线|黄|蓝|绿|橙|紫|狐狸分|狐狸只数|终分|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"+"\n".join("|"+label+"|"+"|".join(map(str,r["score"]+[r["foxes"],sum(r["score"])]))+"|" for label,r in [("1-Roll",one),("0-Roll",zero)]))
    lines=["|步|实际 / 替代|原局续走终分|换骰均分|均值差 [95% CI]|","|---:|---|---:|---:|---:|"]
    for t in one["steps"]:
        if t["alt"] is None:continue
        test=next(r for r in data if "samples" in r and r["n"]==t["n"])
        assert all(e[3]==t["action"] for e in test["estimates"])
        a,b=np.array(test["samples"]).T
        x,y=map(sum,t["alt"])
        lines.append(f'|{t["n"]}|{action(t["action"])} / {action(t["zero"])}|{x} / {y}|{a.mean():.2f} / {b.mean():.2f}|{delta(a-b)}|')
    out.append("\n".join(lines))
    if seed==9000056:
        out.append("""前 16 步相同。把 0-Roll 的选择逐个换成记录动作，剩余步骤仍用 0-Roll，原局终分从 **296 → 278 → 106**。第 28 步的白 3 填黄取代重掷，对这条骰序损失 172 分。但换骰后平均多 1.45 分，不能凭这次结果认定决策错误。

第 34 步双方都取蓝 9。此时黄区没有完整得分列，局面依赖最后的连锁奖励。第 36 步选紫 4 后，最后被动盘只有黄 1、蓝 1、紫 3。蓝白合计 7 已填，紫 3 不大于上一个 4，唯一合法动作黄 1 填第 3 行第 1 列，无法完成整列。两次重掷不能用于被动阶段，也没有额外取骰。黄区 0 分使两只狐狸全部失效。对照路线的黄区与狐狸合计多出 142 分，占总差 190 分的约 75%。

第 34 步若改重掷，原局随后用 0-Roll 可得 299。换骰后蓝 9 平均多约 3 分，但低于 200 分的比例从 0.54% 升至 3.91%。这是有实测依据的风险取舍。第 36 步取紫 4 后只剩一次随机事件，重算的 1-Roll 约 298 分，独立换骰约 297 分。实际的 106 分属于极差结果，不能用它单独判定预测均值失准。""")
    else:
        out.append("""前 18 步相同。逐个引入改选，原局终分为 **264 → 144 → 133 → 161**。第 19 步橙 1 代替白骰填蓝 9，错过一次重掷奖励。第 21、22 步耗光重掷，进入第 5 轮时对照路线还有 3 次。第 28 步再损失 11 分，第 39 步额外取白 5 填黄反而挽回 28 分。最后只拿到一只狐狸，紫区 19 分，狐狸分比对照少 56 分。

第 35 步是两种策略在这条轨迹上共同的可疑选择。骰面 6、6、6、2、1、5，取白 5 记橙后，橙 2 和紫 1 被移走。下一掷黄 3、蓝 3、绿 6，黄 3 已填、蓝白之和 8 已填，无重掷，只能走绿。若第 35 步取橙 2，原局随后统一用 0-Roll 会得到 223，原选同口径为 133。换骰后橙 2 平均多 3.70 分，低于 200 分的比例从 30.49% 降到 19.29%。这支持局部动作排序有误的解释，但续走策略限定为 0-Roll，不能证明完整 1-Roll 下的最优动作。""")
    lines=["### 第六轮重点局面 · 每动作 4,096 组新骰面","","仅列重算 1-Roll 排名前三的动作。后续统一用 0-Roll。","","|步|动作|重算 1-Roll|续走均分|低于 200|原骰序续走|","|---:|---|---:|---:|---:|---:|"]
    for r in sorted((r for r in data if "probes" in r),key=lambda r:r["n"]):
        options=next(x["options"] for x in data if "options" in x and x["n"]==r["n"])
        for a,q,z in r["probes"]:
            original=next(sum(points) for act,_,points in options if act==a)
            lines.append(f'|{r["n"]}|{action(a)}|{q:.2f}|{np.mean(z):.2f}|{np.mean(np.array(z)<200):.2%}|{original}|')
    out.extend(["\n".join(lines),"### 1-Roll 逐步复盘",track(one),"### 0-Roll 独立路线",track(zero)])
out.append("""## 复现与原始数据

[逐步状态、投骰、备选动作和模拟终分](data/phase5b/phase5b-low.jsonl)由 [Rust 复盘程序](../engine/examples/low_scores.rs)生成。原始选骰索引只用来回放。反事实评估的未来骰面与模型隔离，独立模拟环境种子分别从 4200000000、4300000000 开始。配对区间用均值 ± 1.96 倍标准误，未做多重比较调整。每处首次计时复算沿用原搜索种子，另外四次按一亿递增。重新运行时采样量和数值随负载波动。

在仓库根目录运行以下命令。新轨迹写入新文件，报告脚本默认从已存档数据重建。

~~~powershell
cargo run --release --manifest-path engine/Cargo.toml --example low_scores | Out-File -Encoding ascii -NoClobber engine/target/low-repeat.jsonl
.venv/Scripts/python.exe training/low_scores.py
~~~""")
(root/"phase5b-low.md").write_text("\n\n".join(out)+"\n",encoding="utf8")
