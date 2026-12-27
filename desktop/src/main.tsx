import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import { invoke } from "@tauri-apps/api/core";
import {
  Undo2,
  Redo2,
  Save,
  FolderOpen,
  Plus,
  Dices,
  RotateCw,
  History,
  Check,
  ArrowRight,
  CircleHelp,
  X,
  Trophy,
} from "lucide-react";
import "./style.css";

type Mark =
  | "Green"
  | { Yellow: number }
  | { Blue: number }
  | { Orange: number }
  | { Purple: number };
type Action =
  "RollAgain" | "Finish" | { Fill: Mark } | { Take: [number, Mark] };
type Move =
  | { action: Action }
  | { chance: { faces: number[]; proximity: number[] | null } };
type Game = {
  regular: number[];
  spent: number[];
  events: Move[];
  history: [number, boolean][];
  previews: number[];
  estimates: number[];
  s: {
    round: number;
    passive: boolean;
    phase: string;
    attempts: number;
    dice: number[];
    pool: number;
    tray: number;
    used: number;
    rerolls: number;
    extras: number;
    pending: string[];
    yellow: number;
    blue: number;
    green: number;
    orange: number[];
    purple: number[];
    scores: number[];
    foxes: number;
    actions: Action[];
  };
};
const colors = ["黄", "蓝", "绿", "橙", "紫", "白"],
  keys = ["Yellow", "Blue", "Green", "Orange", "Purple"];
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const yellow = [3, 6, 5, 0, 2, 1, 0, 5, 1, 0, 2, 4, 0, 3, 4, 6];
const tracks = [
  ["≥1", "≥2", "≥3", "≥4", "≥5", "≥1", "≥2", "≥3", "≥4", "≥5", "≥6"],
  ["", "", "", "×2", "", "", "×2", "", "×2", "", "×3"],
  ["", "", "", "", "", "", "", "", "", "", ""],
];
const markOf = (a: Action) =>
  typeof a === "string" ? null : "Fill" in a ? a.Fill : a.Take[1];
const area = (m: Mark) => (m === "Green" ? 2 : keys.indexOf(Object.keys(m)[0]));
const value = (m: Mark) => (m === "Green" ? "" : Object.values(m)[0]);
function describe(e: Move) {
  if ("chance" in e)
    return "掷骰  " + e.chance.faces.filter(Boolean).join(" · ");
  const a = e.action;
  if (typeof a === "string") return a === "RollAgain" ? "使用重掷" : "结束选择";
  const m = markOf(a)!,
    v = value(m);
  return (
    ("Fill" in a ? "奖励" : colors[a.Take[0]] + "骰") +
    " → " +
    colors[area(m)] +
    "区 " +
    (area(m) === 0 ? yellow[Number(v)] + " (" + (Math.floor(+v/4)+1) + "行" + (+v%4+1) + "列)" : v)
  );
}
function Die({ n }: { n: number }) {
  return (
    <span className="die">
      {range(9).map((i) => (
        <i
          key={i}
          className={
            ["", "4", "08", "048", "0268", "02468", "023568"][n].includes(
              String(i),
            )
              ? "pip"
              : ""
          }
        />
      ))}
    </span>
  );
}
const auto = "foxzero-v1",
  slot = auto + "-save";
const encode = (events:Move[]) => JSON.stringify({version:2,events});
function App() {
  const [playing, play] = useState(false);
  const [delay, speed] = useState(1500);
  const [assist, hints] = useState(true);
  const [review, loadReview] = useState<{seed:number; frames:Game[]}>();
  const [cursor, seek] = useState(0);
  const [live, set] = useState<Game>(),
    [future, redo] = useState<Move[]>([]),
    [die, select] = useState(-1),
    [preview, show] = useState(-1),
    [modal, dialog] = useState(""),
    [notice, tell] = useState("");
  const game = review ? review.frames[cursor] : live;
  const archive = review?.frames.at(-1);
  const busy = useRef(false);
  function jump(index:number) {
    play(false);
    show(-1);
    select(-1);
    seek(index);
  }
  async function openReview(seed:number) {
    if (busy.current) return;
    play(false);
    busy.current = true;
    try {
      const frames = seed ? await invoke<Game[]>("review", {seed}) : [];
      jump(0);
      loadReview(seed ? {seed, frames} : undefined);
    } catch (err) {
      toast("复盘载入失败 " + String(err));
    } finally {
      busy.current = false;
    }
  }
  function toast(msg: string) {
    tell(msg);
    setTimeout(() => tell(""), 2300);
  }
  async function run(events: Move[], roll = false, next: Move[] = []) {
    if (busy.current || review) return;
    busy.current = true;
    try {
      const g = await invoke<Game>("play", { events, roll });
      set(g);
      if (g.s.phase === "End") play(false);
      redo(next);
      select(-1);
      show(-1);
      dialog(g.s.phase === "End" ? "终局结算" : "");
      localStorage.setItem(auto, encode(g.events));
    } catch (err) {
      play(false);
      toast("操作失败 " + String(err));
      if (!game && events.length) void setTimeout(() => run([]), 10);
    } finally {
      busy.current = false;
    }
  }
  async function restore(key:string) {
    try {
      const data=JSON.parse(localStorage.getItem(key) || "[]");
      const events=Array.isArray(data) ? await invoke<Move[]>("migrate",{events:data}) : data.events;
      await run(events);
    } catch {
      toast("无法读取存档");
      if(!game) await run([]);
    }
  }
  useEffect(() => {
    try {
      void restore(auto);
    } catch {
      void run([]);
    }
  }, []);
  const ranking = game ? range(game.estimates.length).sort((a,b) =>
    game.estimates[b] - game.estimates[a]) : [];
  function step() {
    if (!game || game.s.phase === "End") return;
    if (archive) {
      show(-1);
      seek(cursor+1);
      if (cursor+1 === archive.events.length) play(false);
      return;
    }
    if (ranking.length === 0) void run(game.events, true);
    else void run([...game.events, { action: game.s.actions[ranking[0]] }]);
  }
  useEffect(() => {
    if (!playing || modal || !game) return;
    const timer = window.setTimeout(step, delay);
    return () => window.clearTimeout(timer);
  }, [playing, delay, game, modal]);
  useEffect(() => {
    if (!archive || modal) return;
    function key(e:KeyboardEvent) {
      if (e.target instanceof HTMLSelectElement || e.target instanceof HTMLInputElement) return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        jump(Math.max(0, Math.min(archive!.events.length, cursor + (e.key === "ArrowRight" ? 1 : -1))));
      }
    }
    window.addEventListener("keydown",key);
    return () => window.removeEventListener("keydown",key);
  }, [archive,cursor,modal]);
  if (!game) return <main>{notice || "正在准备棋盘…"}</main>;
  const { s, events, history, previews } = game,
    actions = s.actions,
    N = events.length,
    total = s.scores.reduce((a, b) => a + b, 0);
  const bonus = s.pending.length > 0,
    extra = s.phase === "Extras" && !bonus,
    end = s.phase === "End",
    rolling = s.phase === "Roll" && !bonus;
  // Sort display slots only. Engine actions and masks use the original color index.
  const diceOrder = range(s.dice.length).sort((a, b) => s.dice[a] - s.dice[b] || a - b);
  const chosen = die;
  const nextMove = archive?.events[N];
  const recorded = nextMove && "action" in nextMove ? nextMove.action : undefined;
  const focus = preview >= 0 && (assist || playing || review) ? actions[preview] :
    recorded ?? (assist || playing ? actions[ranking[0]] : undefined);
  const target = focus && markOf(focus);
  const doAction = (a: Action) => run([...events, { action: a }]);
  const title = bonus
    ? s.pending.at(-1) === "Any"
      ? "第四轮奖励 · 任选一格"
      : actions.length === 1 ? "奖励 · 点击高亮格填入" : "连锁奖励 · 选择高亮格"
    : end
      ? "本局已结束"
      : rolling
        ? "准备掷骰"
        : chosen >= 0
          ? actions.some(a => typeof a !== "string" && "Take" in a && a.Take[0] === chosen) ? "点击高亮格填入" : "选择一颗骰子"
          : extra
            ? "可使用额外骰"
            : s.passive
              ? actions.some(
                  (a) =>
                    typeof a !== "string" &&
                    "Take" in a &&
                    s.tray & (1 << a.Take[0]),
                )
                ? "从银盘选择一颗骰子"
                : "银盘不可用 · 选盘外骰"
              : "选择一颗骰子";
  function cell(
    c: number,
    i: number,
    label: React.ReactNode,
    filled: boolean,
    hint = "",
  ) {
    const next = [0, 0, s.green, s.orange.length, s.purple.length][c];
    const index = actions.findIndex((a) => {
      const m = markOf(a);
      return (
        m &&
        area(m) === c &&
        (c >= 2 ? i === next : value(m) === i) &&
        typeof a !== "string" &&
        ("Fill" in a || chosen < 0 || a.Take[0] === chosen)
      );
    });
    const highlighted = !filled && index >= 0;
    const enabled = highlighted && (bonus || chosen >= 0);

    const x =
      c === 0
        ? 56.5 + 54 * (i % 4)
        : c === 1
          ? 362 + 54.5 * ((i - 1) % 4)
          : 103 + 47.6 * i;
    const y =
      c === 0
        ? 361 + 51.3 * Math.floor(i / 4)
        : c === 1
          ? 419 + 51.2 * Math.floor((i - 1) / 4)
          : [670, 760, 849][c - 2];
    const text = filled
      ? c < 3
        ? "✕"
        : label
      : enabled
        ? c >= 3
          ? value(markOf(actions[index])!)
          : ""
        : "";
    return (
      <button
        key={c + "-" + i}
        style={pos(x, y)}
        className={
          "spot " + (filled ? "written " : "") + (highlighted ? "legal" : "") +
          (target && area(target) === c && (c >= 2 ? i === next : value(target) === i) ? " suggested" : "")
        }
        disabled={!enabled || !!review}
        onMouseEnter={() => show(index)}
        onMouseLeave={() => show(-1)}
        onClick={() => doAction(actions[index])}
        aria-label={colors[c] + "区 " + label}
        title={enabled ? "落子后 " + previews[index] + " 分" : hint}
      >
        {text}
      </button>
    );
  }
  function pos(x: number, y: number) {
    return {
      left: ((x - 3) / 627) * 100 + "%",
      top: ((y - 20) / 888) * 100 + "%",
    };
  }
  const picked: number[] = [];
  const [spent, added] = game.spent;
  events.forEach((e, i) => {
    if (!("action" in e)) return;

    const a = e.action;
    if (typeof a === "string" || !("Take" in a)) return;
    if (
      history[i][0] === s.round &&
      !history[i][1] &&
      !s.passive &&
      game.regular.includes(i) &&
      !(s.tray & (1 << a.Take[0])) &&
      !picked.includes(a.Take[0])
    )
      picked.push(a.Take[0]);
  });
  // In solo passive play the three off-platter dice represent the other player's picks.
  const onPaper = s.passive && s.tray
    ? diceOrder.filter(d => !(s.tray & (1 << d)))
    : picked;
  const platter = diceOrder.filter(d => s.tray & (1 << d));
  const loose = diceOrder.filter(d => s.pool & (1 << d));
  function renderDie(d: number, slot?: number) {
    const onSheet = slot !== undefined;
    const interactive = !bonus && (s.phase === "Pick" || extra);
    return (
      <button
        key={d}
        type="button"
        className={ (onSheet ? "placed" : "piece") + " c" + d + (chosen === d ? " selected" : "") +
          (focus && typeof focus !== "string" && "Take" in focus && focus.Take[0] === d ? " suggested" : "") }
        style={slot === undefined ? undefined : pos(60, 77 + 96 * slot)}
        aria-label={colors[d] + "骰 " + (s.dice[d] || "待掷")}
        aria-pressed={chosen === d}
        disabled={!interactive || !!review}
        onClick={() => select(chosen === d ? -1 : d)}
      >
        <Die n={s.dice[d]} />
      </button>
    );
  }
  const panel = (
    <div className="sheet">
      <div className="round" style={pos(149 + (s.round - 1) * 87, 62)} />
      {onPaper.map((d, i) => renderDie(d, i))}
      {[s.rerolls, s.extras].map((left, j) =>
        range(left + [spent, added][j]).map((i) => (
          <span
            key={j + "-" + i}
            className="token"
            style={pos(215 + i * 59.5, 173 + j * 97)}
          >
            {i < [spent, added][j] ? "×" : "●"}
          </span>
        )),
      )}
      {yellow.map((v, i) =>
        v ? cell(0, i, v, Boolean(s.yellow & (1 << i))) : null,
      )}
      {range(11).map((i) => cell(1, i + 2, i + 2, Boolean(s.blue & (1 << i))))}
      {tracks.map((row, j) =>
        row.map((t, i) => {
          const values = [Array(s.green).fill("✓"), s.orange, s.purple][j];
          return cell(j + 2, i, values[i] ?? (t || i + 1), i < values.length);
        }),
      )}
    </div>
  );
  const reset = () => run([]);
  return (
    <main onClickCapture={e => {
      if (!(e.target as HTMLElement).closest(".ai-controls")) play(false);
    }}>
      <section className="card log" id="history" popover="auto">
            <div className="caption">
              <History />
              操作记录
              <div className="space" />
              <small>{N}{archive && "/"+archive.events.length} 步</small><button popoverTarget="history" popoverTargetAction="hide" aria-label="关闭记录"><X/></button>
            </div>
            <div className="list">
              {!N && !review && (
                <p>
                  掷出第一把骰子
                  <br />
                  开始你的六轮挑战
                </p>
              )}
              {(archive?.events ?? events)
                .map((e, i) => (
                  <div key={i}>
                    <small>
                      {i+1} · {(archive?.history ?? history)[i][0]}轮{(archive?.history ?? history)[i][1] ? "被" : "主"}
                    </small>
                    <button title="回到此步之前，查看 AI 估分" onClick={() => {
                      document.getElementById("history")?.hidePopover();
                      if (review) return jump(i);
                      hints(true);
                      void run(events.slice(0,i), false, [...events.slice(i), ...future]);
                    }}>{describe(e)}</button>
                  </div>
                ))
                .reverse()}
            </div>
          </section>
      <header>
        <img src="/fox.svg" />
        <h1>FoxZero</h1>
        <select className="tag archive-picker" aria-label="V68 对局复盘" value={review?.seed ?? 0}
          onChange={e => void openReview(+e.target.value)}>
          <option value={0}>{review ? "返回原对局" : "V68 复盘 · 选局"}</option>
          <option value={9002980}>110 分 · 9002980</option>
          <option value={9007356}>330 分 · 9007356</option>
          <option value={9008409}>330 分 · 9008409</option>
          <option value={9008958}>331 分 · 9008958</option>
        </select>
        <div className="space" />
        <button
          popoverTarget="history"><History/>操作记录</button>
        {review ? <button className="primary" onClick={() => void openReview(0)}>退出复盘</button> : <>
        <button title="撤销"
          disabled={!N}
          onClick={() =>
            run(events.slice(0, -1), false, [events[N - 1], ...future])
          }
        >
          <Undo2 />
        </button>
        <button
          title="重做"
          disabled={!future.length}
          onClick={() => run([...events, future[0]], false, future.slice(1))}
        >
          <Redo2 />
        </button>
        <button
          onClick={() => {
            localStorage.setItem(slot, encode(events));
            toast("本地存档已保存");
          }}
        >
          <Save />
          保存
        </button>
        <button
          onClick={() =>
            localStorage.getItem(slot)
              ? dialog("读取存档")
              : toast("还没有手动存档")
          }
        >
          <FolderOpen />
          读档
        </button>
        <button title="玩法" onClick={() => dialog("玩法提示")}>
          <CircleHelp />
        </button>
        <button
          className="primary"
          onClick={() => (N ? dialog("开始新局") : reset())}
        >
          <Plus />
          新游戏
        </button>
        </>}
      </header>
      <article>
        <div className="left">
          <section className="felt">
            <div className="top">
              <b>第 {s.round} / 6 轮</b>
              <span>
                {s.passive ? "被动回合" : "主动回合"} ·{" "}
                {extra
                  ? "额外骰"
                  : end
                    ? "结束"
                    : s.passive
                      ? "银盘"
                      : Math.min(3, s.attempts + 1) + " / 3"}
              </span>
              <div className="space" />
              <span>↻ 重掷 {s.rerolls}</span>
              <span>＋ 额外骰 {s.extras}</span>
            </div>
            <div className="tabletop">
              <div className="platter" role="group" aria-label="银盘">
                <div className="plate-content">{platter.map(d => renderDie(d))}</div>
              </div>
              <div className="loose" role="group" aria-label="可重投区域">
                {loose.map(d => renderDie(d))}
              </div>
            </div>
            <div className="bar">
              {archive ? <div className="scrubber">
                <b>复盘 · {N} / {archive.events.length} 步</b>
                <input aria-label="复盘进度" type="range" min={0} max={archive.events.length}
                  value={N} onChange={e => jump(+e.target.value)}/>
                <div>
                  <button disabled={!N} onClick={() => jump(N-1)}>← 上一步</button>
                  <button className="accent" disabled={end} onClick={() => jump(N+1)}>下一步 →</button>
                </div>
                <span>{end ? "复盘结束" : recorded ? "将执行 · "+describe({action:recorded}) : "下一步 · 原局掷骰"}</span>
              </div> : <>
              <b>{title}</b>
              <div className="space" />
              {rolling && (
                <button className="accent" onClick={() => run(events, true)}>
                  <Dices />
                  掷骰
                </button>
              )}
              {actions.includes("RollAgain") && (
                <button onClick={() => doAction("RollAgain")}>
                  <RotateCw />
                  重掷
                </button>
              )}
              {actions.includes("Finish") && (
                <button className="accent" onClick={() => doAction("Finish")}>
                  {extra ? "结束回合" : "跳过"}
                  <ArrowRight />
                </button>
              )}
              {end && (
                <button onClick={() => dialog("终局结算")}>查看结算</button>
              )}
              </>}
            </div>
          </section>
        </div>
        {panel}
        <aside>
          <section className="card assistant">
            <div className="ai-head">
              <strong>AI 助手 · V68</strong>
              {review ? <button onClick={() => jump(0)}>回到开局</button> : <button aria-pressed={assist} disabled={playing} onClick={() => hints(!assist)}>
                {assist || playing ? "提示开" : "提示关"}
              </button>}
            </div>
            <div className="ai-controls">
              <button className="primary" disabled={end} onClick={() => {
                select(-1); show(-1); play(!playing);
              }}>{playing ? "Ⅱ 暂停" : review ? "▶ 播放" : "▶ 自动玩"}</button>
              <button disabled={end || playing} onClick={step}>单步</button>
              <select aria-label="自动玩速度" value={delay} onChange={e => speed(+e.target.value)}>
                <option value={3000}>慢速</option>
                <option value={1500}>常速</option>
                <option value={350}>快速</option>
              </select>
            </div>
            <small className="ai-last">{N ? "上步 · " + describe(events[N-1]) : "无搜索 · 验证均分 287.30"}</small>
            {end ? <p>本局终分 {total} · 可从操作记录复盘</p>
              : !assist && !playing && !review ? <p>已隐藏推荐与落点提示</p>
              : rolling ? <p>等待掷骰，骰面确定后显示推荐</p>
              : <>
                <div className="ai-row ai-label"><span>动作 · {ranking.length}</span><span>预计终分</span><span>差距</span></div>
                <div className="ai-list" key={N}>
                  {ranking.map((idx, rank) => {
                    const score = game.estimates[idx];
                    return <button key={idx} className={"ai-row" + (rank === 0 ? " top-pick" : "")}
                      title={(review ? "复盘只读 · " : "点击执行 · ")+"行动后即时得分 " + previews[idx]}
                      onMouseEnter={() => show(idx)} onMouseLeave={() => show(-1)}
                      onClick={() => review ? play(false) : doAction(actions[idx])}>
                      <span>{describe({action:actions[idx]})}</span>
                      <b>{score.toFixed(1)}</b>
                      <span>{rank === 0 ? "首选" : (game.estimates[ranking[0]]-score).toFixed(1)}</span>
                    </button>
                  })}
                </div>
              </>}
          </section>
          <section className="card score">
            <div className="caption">
              <Trophy />
              当前得分
            </div>
            <div className="total">
              {total}
              <small> 分</small>
              {preview >= 0 && <em> → {previews[preview]}</em>}
            </div>
            {s.scores.map((v, i) => (
              <div className={"line c" + i} key={i}>
                <i />
                {i === 5 ? "狐狸 × " + s.foxes : colors[i] + "色区"}
                <div className="space" />
                <b>{v}</b>
              </div>
            ))}
          </section>
          
        </aside>
      </article>
      {notice && <div className="toast">{notice}</div>}
      {modal && (
        <div className="shade">
          <section className="card popup">
            <button className="close" onClick={() => dialog("")}>
              <X />
            </button>
            <h2>{modal}</h2>
            {modal === "玩法提示" ? (
              <>
                <p>
                  掷骰后点击一颗骰子，再点击高亮格。白骰可选任意颜色，蓝区始终使用蓝白之和。主动选择后，更小的骰子会进入银盘。
                </p>
                <p>
                  被动时在银盘选一颗。若均无法使用，改选盘外骰。额外骰允许重复使用普通选择的骰子，每颗每回合只能加用一次。
                </p>
                <p>
                  黄色满列得分，左上至右下对角线送额外骰。蓝色按格数计分。绿色须达到门槛，橙色按倍率计分，紫色递增，6
                  后重置。每只狐狸获得最低颜色分。
                </p>
                <p>↻ 重掷　+1 额外骰　彩色 × 自选格</p>
              </>
            ) : modal === "终局结算" ? (
              <>
                <div className="total">{total} 分</div>
                <p>
                  五色合计 {total - s.scores[5]} 分 · 狐狸奖励 {s.scores[5]} 分
                </p>
                <button className="primary" onClick={reset}>
                  再玩一局
                </button>
              </>
            ) : (
              <>
                <p>当前进度将被替换，手动存档会保留。</p>
                <button
                  className="primary"
                  onClick={() =>
                    modal === "读取存档"
                      ? restore(slot)
                      : reset()
                  }
                >
                  <Check />
                  确认
                </button>
              </>
            )}
          </section>
        </div>
      )}
    </main>
  );
}
createRoot(document.getElementById("root")!).render(<App />);

