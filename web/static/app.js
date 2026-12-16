(() => {
  const $ = (id) => document.getElementById(id);
  // 自报版本：排查"浏览器还在跑旧 app.js"最直接的办法就是看 Console 里这行有没有。
  const APP_VERSION = "20261016b-queen-comment";
  console.log(`[${APP_VERSION}] app.js 已加载（含 QUEEN 结构化解说面板）`);
  const BRAND_NAME = "LLMDB";
  const BRAND_FULL = "FunLLM Duel Board";
  const BRAND_BY = "FunLLM Duel Board · author：ZZH";
  const BRAND_TITLE = `${BRAND_FULL}（${BRAND_NAME}） author：ZZH`;
  const LLM_NAME = "LLMDB棋语";
  const LLM_MODES = new Set(["xiangqi", "chess", "go9", "go13", "go19", "gomoku15", "gomoku19"]);
  const lobby = $("lobby");
  const table = $("table");
  const boardEl = $("board");
  const statusEl = $("status");
  const commentEl = $("comment");
  const chatLogEl = $("chatLog");
  const chatForm = $("chatForm");
  const chatInput = $("chatInput");
  const chatBox = $("chatBox");
  const llmChatPreview = $("llmChatPreview");
  let chatGreeted = false;
  // QUEEN 不会聊天，但它每手都广播结构化解说，复用同一个面板展示。
  let queenTalking = false;
  const movesEl = $("moves");
  const shareUrl = $("shareUrl");
  const roomMeta = $("roomMeta");
  const poolBox = $("poolBox");
  const poolEl = $("pool");
  const modeBadge = $("modeBadge");
  const lobbyHint = $("lobbyHint");
  const engineHint = $("engineHint");
  const tableEngine = $("tableEngine");
  const phaseHint = $("phaseHint");
  const gameTypePanel = $("gameTypePanel");
  const modePanel = $("modePanel");
  const gameOptions = $("gameOptions");

  let catalog = null;
  let ws = null;
  let mode = "jieqi";
  let gameType = "xiangqi";
  let state = null;
  let role = "spectator";
  let selected = null;
  let flipped = false;
  let roomId = new URLSearchParams(location.search).get("room") || "";
  let pendingDest = null;

  const FILES = "abcdefghijklmnopqrs";
  const SIM_NAMES = { r: "车", n: "马", c: "炮", a: "仕", b: "相", p: "兵" };
  const GUESS_NAMES = { k: "将帅", r: "车", n: "马", c: "炮", a: "仕", b: "相", p: "兵" };
  const CHESS_SYMBOLS = {
    K: "♔", Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙",
    k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟",
  };

  fetch("/api/modes")
    .then((r) => r.json())
    .then((meta) => {
      catalog = meta;
      buildLobby(meta);
    })
    .catch(() => buildLobby({
      default_mode: "jieqi",
      game_types: [
        { id: "xiangqi", name: "中国象棋", short: "揭棋、暗棋与多种象棋变体" },
        { id: "chess", name: "国际象棋", short: "标准 8×8 国际象棋" },
        { id: "go", name: "围棋", short: "9、13、19 路中国数子规则" },
        { id: "gomoku", name: "五子棋", short: "15、19 路无禁手五子棋" },
      ],
      modes: [
        { id: "jieqi", name: "揭棋", short: "默认玩法", rules: ["将帅明放，其余扣放，走子翻开。"], rules_title: "揭棋", diagram: "start-dark" },
        { id: "xiangqi", name: "中国象棋", short: "传统规则", rules: ["红先黑后。"], rules_title: "中国象棋", diagram: "start-full" },
      ],
      levels: [...Array(10)].map((_, i) => ({ value: i + 1, label: String(i + 1) })).concat([{ value: 99, label: "自训练" }]),
    }));

  function buildLobby(meta) {
    renderGameTypes(meta.game_types || []);
    mode = meta.default_mode || "jieqi";
    const initial = (meta.modes || []).find((m) => m.id === mode);
    gameType = (initial && initial.game_type) || "xiangqi";
    updateSetupSideLabels();
    renderModes(gameType, meta.modes || []);
    if (roomId) {
      gameTypePanel.hidden = true;
      modePanel.hidden = true;
      gameOptions.hidden = true;
    } else {
      gameTypePanel.hidden = false;
      modePanel.hidden = true;
      gameOptions.hidden = true;
    }
    // Keep the visible brand stable while older running servers still return
    // the previous catalog metadata from their in-memory process.
    document.title = BRAND_TITLE;
    const h1 = document.querySelector(".brand h1");
    if (h1) {
      h1.innerHTML = `${BRAND_NAME} <span class="brand-by">${BRAND_BY}</span>`;
    }
    if (meta.github) {
      const gl = document.getElementById("githubLink");
      if (gl) gl.href = meta.github;
    }
    fillLevelSelect($("level"), meta.levels, 5);
    fillLevelSelect($("levelRed"), meta.levels, 5);
    fillLevelSelect($("levelBlack"), meta.levels, 8);
    $("level").onchange = () => {
      updateEngineHint();
      if (state) send({ type: "level", level: Number($("level").value) });
    };
    updateEngineHint();
    loadAis(mode);
    loadAccess();
  }

  function renderGameTypes(types) {
    const grid = $("gameTypeGrid");
    if (!grid) return;
    grid.innerHTML = "";
    (types || []).forEach((t) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "game-type-card";
      btn.dataset.gameType = t.id;
      btn.innerHTML = `<strong>${t.name}</strong><span>${t.short || ""}</span>`;
      btn.onclick = () => selectGameType(t.id);
      grid.appendChild(btn);
    });
  }

  function renderModes(type, modes) {
    const grid = $("modeGrid");
    if (!grid) return;
    const list = (modes || []).filter((m) => (m.game_type || "xiangqi") === type);
    grid.innerHTML = "";
    list.forEach((m, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "mode-card" + (m.id === "jieqi" ? " jieqi" : "") + (m.group === "imbalance" ? " imbalance" : "");
      if (m.id === mode || (!mode && i === 0)) btn.classList.add("active");
      btn.dataset.mode = m.id;
      btn.innerHTML = `<strong>${m.name}</strong><span>${m.short || ""}</span>`;
      btn.onclick = () => selectMode(m);
      grid.appendChild(btn);
    });
    if (!list.some((m) => m.id === mode) && list[0]) {
      mode = list[0].id;
      grid.querySelector(`[data-mode="${mode}"]`)?.classList.add("active");
    }
    const title = (catalog && (catalog.game_types || []).find((t) => t.id === type))?.name || type;
    $("modeHeading").textContent = `${title}：选择玩法`;
  }

  function selectGameType(type) {
    gameType = type;
    updateSetupSideLabels();
    modePanel.hidden = false;
    gameTypePanel.hidden = true;
    gameOptions.hidden = false;
    renderModes(type, catalog && catalog.modes);
    const modes = (catalog && catalog.modes || []).filter((m) => (m.game_type || "xiangqi") === type);
    if (modes[0]) selectMode(modes[0], true);
    try {
      history.pushState({ gameType: type }, "", `?game=${encodeURIComponent(type)}`);
    } catch (_) {}
  }

  $("btnBackGame").onclick = () => {
    gameTypePanel.hidden = false;
    modePanel.hidden = true;
    gameOptions.hidden = true;
    $("setupWrap").hidden = true;
    battleType = "";
    document.querySelectorAll(".vs-card").forEach((b) => b.classList.remove("active"));
  };

  function loadAccess() {
    fetch("/api/info")
      .then((r) => r.json())
      .then((info) => {
        catalog = Object.assign(catalog || {}, info);
        const box = $("accessBox");
        const urls = info.urls || {};
        const pub = (urls.public || [])[0] || "";
        const lan = (urls.local || []).find((u) => u && !u.includes("127.0.0.1")) || (urls.local || [])[0] || location.origin;
        if ($("lanLinkText")) $("lanLinkText").textContent = lan;
        const a = $("publicLink");
        if (a) {
          if (pub) {
            a.href = pub;
            a.textContent = pub;
          } else {
            a.removeAttribute("href");
            a.textContent = "公网隧道未就绪（请看启动终端）";
          }
        }
        if (box) box.hidden = false;
      })
      .catch(() => {});
  }

  function fillLevelSelect(sel, levels, prefer) {
    if (!sel) return;
    sel.innerHTML = "";
    (levels || []).forEach((lv) => {
      const o = document.createElement("option");
      o.value = lv.value;
      o.textContent = lv.label;
      if (lv.value === prefer) o.selected = true;
      sel.appendChild(o);
    });
  }

  function loadAis(md) {
    fetch("/api/ais?mode=" + encodeURIComponent(md || mode || "jieqi"))
      .then((r) => r.json())
      .then((data) => {
        // 默认“自动”：后端按棋种选当前算力最强的引擎（皮卡鱼/Stockfish/
        // KataGo/Rapfi/变体搜索）；棋语、基础大模型、自训练等仍可手动点选。
        fillEngineSelect($("aiHuman"), data.engines, "auto");
        fillEngineSelect($("aiRed"), data.engines, "auto");
        fillEngineSelect($("aiBlack"), data.engines, "auto");
        document.querySelectorAll(".seat-engine").forEach((sel) => {
          const cur = sel.value;
          fillEngineSelect(sel, data.engines, cur || "auto");
        });
        ["aiHuman", "aiRed", "aiBlack"].forEach((id) => {
          const sel = $(id);
          if (sel && !sel.dataset.llmBound) {
            sel.dataset.llmBound = "1";
            sel.addEventListener("change", syncLlmPreview);
          }
        });
        syncLlmPreview();
      })
      .catch(() => {});
  }

  function fillEngineSelect(sel, engines, prefer) {
    if (!sel) return;
    const keep = prefer || sel.value;
    sel.innerHTML = "";
    const auto = document.createElement("option");
    auto.value = "auto";
    auto.textContent = "自动";
    sel.appendChild(auto);
    (engines || []).forEach((e) => {
      if (!e.available && e.kind !== "selftrain" && e.kind !== "board-llm" && e.kind !== "base-llm") return;
      const o = document.createElement("option");
      o.value = e.id;
      o.textContent = e.name + (e.available ? "" : "（未接入）");
      sel.appendChild(o);
    });
    const ids = [...sel.options].map((o) => o.value);
    sel.value = ids.includes(keep) ? keep : "auto";
  }

  function isBoardLlm(id) {
    return String(id || "").toLowerCase() === "board-llm";
  }

  function isPlaySft(id) {
    return String(id || "").toLowerCase().startsWith("play-sft:");
  }

  function isBaseLlm(id) {
    return ["base-llm", "base-llm-direct", "基础模型", "未微调模型", "raw-llm"]
      .includes(String(id || "").toLowerCase());
  }

  // 盘面接地引擎（grounded-*；旧 ID queen-* 保留兼容）走本机常驻推理服务。
  function isQueen(id) {
    const value = String(id || "").toLowerCase();
    return value.startsWith("grounded-") || value.startsWith("queen");
  }

  function lobbyUsesBoardLlm() {
    if (!LLM_MODES.has(mode)) return false;
    if (battleType === "ai") return isBoardLlm($("aiHuman") && $("aiHuman").value);
    if (battleType === "aivsai") {
      return isBoardLlm($("aiRed") && $("aiRed").value) || isBoardLlm($("aiBlack") && $("aiBlack").value);
    }
    return false;
  }

  function selectedChatEngineName() {
    const ids = [];
    if (battleType === "ai") ids.push($("aiHuman") && $("aiHuman").value);
    if (battleType === "aivsai") {
      ids.push($("aiRed") && $("aiRed").value, $("aiBlack") && $("aiBlack").value);
    }
    return ids.some(isBaseLlm) ? "基础大模型（未微调）" : LLM_NAME;
  }

  function lobbyUsesChatLlm() {
    if (!LLM_MODES.has(mode)) return false;
    if (battleType === "ai") {
      return isBoardLlm($("aiHuman") && $("aiHuman").value) ||
        isBaseLlm($("aiHuman") && $("aiHuman").value) ||
        isPlaySft($("aiHuman") && $("aiHuman").value);
    }
    if (battleType === "aivsai") {
      return isBoardLlm($("aiRed") && $("aiRed").value) ||
        isBoardLlm($("aiBlack") && $("aiBlack").value) ||
        isBaseLlm($("aiRed") && $("aiRed").value) ||
        isBaseLlm($("aiBlack") && $("aiBlack").value) ||
        isPlaySft($("aiRed") && $("aiRed").value) ||
        isPlaySft($("aiBlack") && $("aiBlack").value);
    }
    return false;
  }

  function gameUsesBoardLlm() {
    if (!state || !state.seats) return false;
    return ["w", "b"].some((c) => {
      const seat = state.seats[c];
      return seat && seat.kind === "ai" && isBoardLlm(seat.engine_id);
    });
  }

  function gameUsesChatLlm() {
    if (!state || !state.seats) return false;
    return ["w", "b"].some((c) => {
      const seat = state.seats[c];
      return seat && seat.kind === "ai" &&
        (isBoardLlm(seat.engine_id) || isBaseLlm(seat.engine_id) || isPlaySft(seat.engine_id));
    });
  }

  function gameUsesQueen() {
    if (!state || !state.seats) return false;
    return ["w", "b"].some((c) => {
      const seat = state.seats[c];
      return seat && seat.kind === "ai" && isQueen(seat.engine_id);
    });
  }

  function syncLlmPreview() {
    if (llmChatPreview) {
      llmChatPreview.hidden = !lobbyUsesChatLlm();
      const heading = llmChatPreview.querySelector("strong");
      if (heading) heading.textContent = selectedChatEngineName() + " · 边下边聊";
      const note = llmChatPreview.querySelector("p.tiny");
      if (note && selectedChatEngineName().startsWith("基础")) {
        note.textContent = "基础模型未做棋类微调，服务器仍会校验合法着法；本地加载默认使用 CPU。";
      }
    }
    if (engineHint && lobbyUsesBoardLlm()) {
      engineHint.textContent = "已选 LLMDB棋语：开局后会一边走棋一边说话，并说明自己执哪一方。";
    } else if (engineHint && lobbyUsesChatLlm()) {
      engineHint.textContent = "已选基础大模型：未做棋类微调，开局后会按棋盘和合法着法直接对弈。";
    }
  }

  function syncChatBox() {
    if (!chatBox) return;
    const chatty = gameUsesChatLlm();
    // 面板可见性与「能不能对话」分开：QUEEN 不会聊天，但它每手都会广播
    // 结构化解说，也要用这个面板展示；输入框只留给真正会聊的模型。
    const on = !table.hidden && (chatty || gameUsesQueen() || queenTalking);
    chatBox.hidden = !on;
    // 只有 QUEEN（解说）时把面板放高一点，五段分析塞得下。
    chatBox.classList.toggle("queen", !!(on && !chatty));
    if (chatForm) chatForm.hidden = !(on && chatty);
    const modeEl = $("chatMode");
    if (modeEl) modeEl.textContent = chatty ? "边下边聊" : "结构化解说";
    const title = $("chatTitle");
    if (title && state && state.seats) {
      const hasBase = ["w", "b"].some((c) => {
        const seat = state.seats[c];
        return seat && seat.kind === "ai" && isBaseLlm(seat.engine_id);
      });
      const queenSeat = ["w", "b"].some((c) => {
        const seat = state.seats[c];
        return seat && seat.kind === "ai" && isQueen(seat.engine_id);
      });
      title.textContent = hasBase ? "基础大模型" : queenSeat ? "盘面接地模型" : LLM_NAME;
    }
    if (on && chatty && !chatGreeted) {
      chatGreeted = true;
      appendChat("ai", title ? title.textContent : LLM_NAME, "可以边下棋边跟我说话。问规则、问我执哪一方、问这步什么意思都可以。");
    }
  }

  function setChatThinking(on) {
    if (!chatLogEl) return;
    let el = $("chatThinking");
    if (on) {
      syncChatBox();
      if (!el) {
        el = document.createElement("p");
        el.id = "chatThinking";
        el.className = "chat-line ai thinking";
        el.textContent = (($("chatTitle") && $("chatTitle").textContent) || LLM_NAME) + "正在想…";
        chatLogEl.appendChild(el);
      }
      chatLogEl.scrollTop = chatLogEl.scrollHeight;
    } else if (el) {
      el.remove();
    }
  }

  function selectMode(m) {
    document.querySelectorAll(".mode-card").forEach((b) => b.classList.toggle("active", b.dataset.mode === m.id));
    mode = m.id;
    updateEngineHint();
    loadAis(mode);
    showRules(m);
  }

  function updateEngineHint() {
    if (!catalog || !engineHint) return;
    const lv = Number($("level").value || 5);
    const m = (catalog.modes || []).find((x) => x.id === mode);
    const name = m ? m.name : mode;
    fetch("/api/info")
      .then((r) => r.json())
      .then((info) => {
        const modes = info.modes || [];
        const hit = modes.find((x) => x.id === mode);
        engineHint.textContent = `${name} · 难度 ${lv === 99 ? "自训练" : lv}（引擎与参数在对局侧栏同步显示）`;
        if (hit) engineHint.textContent = `${name} · 点选难度后，对局中会显示当前引擎名称、算法与搜索参数`;
      })
      .catch(() => {
        engineHint.textContent = `${name} · 难度 ${lv === 99 ? "自训练" : lv}`;
      })
      .finally(() => syncLlmPreview());
  }

  function showRules(m) {
    $("ruleTitle").textContent = m.rules_title || m.name;
    $("ruleList").innerHTML = (m.rules || []).map((t) => `<li>${t}</li>`).join("");
    $("ruleDiagram").innerHTML = diagramHtml(m.diagram, m.id);
    $("ruleModal").hidden = false;
  }

  $("ruleOk").onclick = () => {
    $("ruleModal").hidden = true;
  };
  $("ruleModal").addEventListener("click", (ev) => {
    if (ev.target === $("ruleModal")) $("ruleModal").hidden = true;
  });

  const PIECE_NAMES = {
    K: "帅", A: "仕", B: "相", N: "马", R: "车", C: "炮", P: "兵", M: "满",
    k: "将", a: "士", b: "象", n: "马", r: "车", c: "砲", p: "卒", m: "满",
  };
  const XQ_START = [
    "RNBAKABNR",
    ".........",
    ".C.....C.",
    "P.P.P.P.P",
    ".........",
    ".........",
    "p.p.p.p.p",
    ".c.....c.",
    ".........",
    "rnbakabnr",
  ];

  function mutateRank(row, fn) {
    const a = row.split("");
    fn(a);
    return a.join("");
  }

  function ranksToPieces(rows, opts) {
    const darkExceptKing = !!(opts && opts.darkExceptKing);
    const pieces = [];
    rows.forEach((row, r) => {
      [...row].forEach((ch, f) => {
        if (!ch || ch === ".") return;
        const king = ch === "K" || ch === "k";
        const isRed = ch === ch.toUpperCase();
        pieces.push({
          f, r, ch,
          color: isRed ? "w" : "b",
          dark: !!(opts && opts.allDark) || (darkExceptKing && !king),
          superP: ch === "M" || ch === "m",
        });
      });
    });
    return pieces;
  }

  function startPieces(id) {
    if (id === "anqi") {
      const pieces = [];
      for (let r = 0; r < 4; r++) {
        for (let f = 0; f < 8; f++) pieces.push({ f, r, ch: "X", color: "w", dark: true, superP: false });
      }
      return pieces;
    }
    let rows = XQ_START.slice();
    if (id === "manchu") {
      rows[0] = mutateRank(rows[0], (a) => { a[0] = "M"; a[1] = "."; a[7] = "."; a[8] = "."; });
      rows[2] = ".........";
    } else if (id === "bawang") {
      rows[0] = "R...K....";
      rows[2] = ".........";
      rows[3] = ".........";
    } else if (id === "wuhu") {
      rows[0] = mutateRank(rows[0], (a) => { a[0] = "."; a[1] = "."; a[7] = "."; a[8] = "."; });
      rows[2] = ".........";
    }
    const dark = id === "jieqi" || id === "zhencha";
    return ranksToPieces(rows, { darkExceptKing: dark });
  }

  function rulePt(f, r, files, ranks) {
    return [f + 0.5, ranks - 1 - r + 0.5];
  }

  function ruleSvg(files, ranks, river, palace) {
    const line = (f1, r1, f2, r2, w) => {
      const a = rulePt(f1, r1, files, ranks);
      const b = rulePt(f2, r2, files, ranks);
      return `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#5c3317" stroke-width="${w || 0.04}"/>`;
    };
    let s = `<svg class="grid-svg" viewBox="0 0 ${files} ${ranks}" preserveAspectRatio="none">`;
    const lastF = files - 1, lastR = ranks - 1;
    for (let r = 0; r < ranks; r++) s += line(0, r, lastF, r);
    if (river && ranks === 10) {
      for (let f = 0; f < files; f++) {
        s += line(f, 0, f, 4);
        s += line(f, 5, f, 9);
      }
      s += line(0, 0, 0, 9, 0.05);
      s += line(lastF, 0, lastF, 9, 0.05);
      const mid = (rulePt(4, 4, files, ranks)[1] + rulePt(4, 5, files, ranks)[1]) / 2 + 0.12;
      s += `<text x="${files / 2}" y="${mid}" text-anchor="middle" fill="#7a1f1f" font-size="0.42">楚河    漢界</text>`;
    } else {
      for (let f = 0; f < files; f++) s += line(f, 0, f, lastR);
    }
    if (palace && ranks === 10 && files === 9) {
      s += line(3, 0, 5, 2);
      s += line(5, 0, 3, 2);
      s += line(3, 9, 5, 7);
      s += line(5, 9, 3, 7);
    }
    return s + "</svg>";
  }

  const CHESS_START = [
    "RNBQKBNR",
    "PPPPPPPP",
    "........",
    "........",
    "........",
    "........",
    "pppppppp",
    "rnbqkbnr",
  ];

  function chessDiagramHtml() {
    let cells = "";
    for (let r = 0; r < 8; r++) {
      for (let f = 0; f < 8; f++) {
        // 与对局棋盘同一套着色：a1（左下）深色、h1（右下）浅色。
        const y = 7 - r;
        cells += `<rect x="${f}" y="${y}" width="1" height="1" fill="${(f + y) % 2 ? "#b58863" : "#f0d9b5"}"/>`;
      }
    }
    let html = `<svg class="grid-svg" viewBox="0 0 8 8" preserveAspectRatio="none">${cells}</svg>`;
    CHESS_START.forEach((row, r) => {
      [...row].forEach((ch, f) => {
        if (ch === ".") return;
        const isWhite = ch === ch.toUpperCase();
        const left = ((f + 0.5) / 8) * 100;
        const top = ((7 - r + 0.5) / 8) * 100;
        html += `<div class="piece chess-p ${isWhite ? "red" : "black"}" style="left:${left}%;top:${top}%;">${CHESS_SYMBOLS[ch] || ""}</div>`;
      });
    });
    return `<div class="rule-board-wrap"><div class="rule-board rule-chess">${html}</div></div><p class="tiny">标准 8×8 棋盘，白方在下、白方先行</p>`;
  }

  function diagramHtml(kind, id) {
    if (kind === "chess") {
      return chessDiagramHtml();
    }
    if (kind === "go" || kind === "gomoku") {
      const size = Number(String(id).match(/(9|13|15|19)$/)?.[1] || (kind === "go" ? 19 : 15));
      return `<div class="rule-board-wrap"><div class="rule-board rule-intersections">${ruleSvg(size, size, false, false)}</div></div><p class="tiny">${size}×${size} 交叉点棋盘</p>`;
    }
    const anqi = id === "anqi" || kind === "anqi";
    const files = anqi ? 8 : 9;
    const ranks = anqi ? 4 : 10;
    const pieces = startPieces(id);
    const caps = {
      jieqi: "将/帅明放，其余按开局位置扣放；暗子走一步即翻开真身",
      xiangqi: "开局全明 · 红下黑上，子走交叉点（与对局棋盘一致）",
      anqi: "4×8 半张盘，32 子全部扣放；翻开定色，或走已翻开的子",
      zhencha: "将/帅明放，其余开局可布成明或暗；暗子可伪装走法",
      manchu: "黑方全子；红方只留帅仕相兵，左车改为满洲车（可走车/马/炮）",
      bawang: "黑方全子；红方仅帅与一车，红方每回合车可连走两步",
      wuhu: "黑方全子；红方帅仕相与五兵，兵一回合可连动两步",
    };
    let html = `<div class="rule-board-wrap"><div class="rule-board${anqi ? " anqi" : ""}${id === "jieqi" || id === "zhencha" ? " jieqi" : ""}">`;
    html += ruleSvg(files, ranks, !anqi, !anqi);
    pieces.forEach((p) => {
      const color = p.color === "w" ? "red" : "black";
      const left = ((p.f + 0.5) / files) * 100;
      const top = ((ranks - 1 - p.r + 0.5) / ranks) * 100;
      const cls = `piece ${color}${p.dark ? " dark" : ""}${p.superP ? " super" : ""}`;
      const name = p.dark ? "" : (PIECE_NAMES[p.ch] || p.ch);
      html += `<div class="${cls}" style="left:${left}%;top:${top}%;">${name}</div>`;
    });
    html += `</div></div><p class="tiny">${caps[id] || ""}</p>`;
    return html;
  }

  let battleType = "";
  function setBattleType(vs) {
    battleType = vs;
    document.querySelectorAll(".vs-card").forEach((b) => {
      b.classList.toggle("active", b.dataset.vs === vs);
    });
    const wrap = $("setupWrap");
    wrap.hidden = false;
    $("optsHuman").hidden = vs !== "ai";
    $("optsAiAi").hidden = vs !== "aivsai";
    $("setupTitle").textContent = vs === "ai" ? "人机对战选项" : "机机对战选项";
    $("btnStart").textContent = vs === "ai" ? "开始人机对局" : "开始机机对局";
    $("btnStart").className = vs === "ai" ? "primary wide" : "gold wide";
    loadAis(mode);
    updateEngineHint();
    wrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  $("pickHumanAi").onclick = () => setBattleType("ai");
  $("pickAiAi").onclick = () => setBattleType("aivsai");
  $("btnStart").onclick = () => {
    if (!battleType) {
      lobbyHint.textContent = "请先点「人机对战」或「机机对战」";
      return;
    }
    startGame(battleType);
  };
  $("btnRoom").onclick = () => startGame("human");
  $("btnPickAi").onclick = () => $("aiFile").click();
  $("aiFile").onchange = () => {
    const f = $("aiFile").files && $("aiFile").files[0];
    if (!f) return;
    $("aiFileName").value = f.name;
    const body = new FormData();
    body.append("file", f);
    const headers = {};
    // 服务端配置了 LLMDB_UPLOAD_TOKEN 时，在浏览器控制台执行
    // localStorage.llmdb_upload_token = "令牌" 后再上传。
    const uploadToken = localStorage.getItem("llmdb_upload_token");
    if (uploadToken) headers.Authorization = "Bearer " + uploadToken;
    fetch("/api/local-ai", { method: "POST", body, headers })
      .then(async (r) => {
        const res = await r.json().catch(() => ({ ok: false, message: "服务器响应异常" }));
        if (!r.ok || !res.ok) {
          lobbyHint.textContent = res.message || ("上传失败（HTTP " + r.status + "）");
          return;
        }
        lobbyHint.textContent = "已加入本地 AI：" + res.name;
        loadAis(mode);
        setTimeout(() => {
          $("aiRed").value = res.id;
          $("aiBlack").value = res.id;
        }, 200);
      })
      .catch(() => (lobbyHint.textContent = "上传失败"));
  };
  $("btnJoin").onclick = () => joinGame(($("joinCode").value || "").trim());
  $("joinCode").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      joinGame(($("joinCode").value || "").trim());
    }
  });
  let copyTimer = 0;
  $("btnCopy").onclick = async () => {
    const text = (shareUrl.value || "").trim();
    if (!text) {
      commentEl.textContent = "暂无分享链接";
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      $("btnCopy").textContent = "已复制";
      clearTimeout(copyTimer);
      copyTimer = setTimeout(() => { $("btnCopy").textContent = "复制"; }, 1200);
    } catch {
      shareUrl.select();
      try { document.execCommand("copy"); } catch (_) {}
    }
  };
  $("btnLobby").onclick = () => (location.href = location.pathname);
  $("btnResign").onclick = () => send({ type: "resign" });
  $("btnNew").onclick = () => send({ type: "new_game", mode: (state && state.mode) || mode });
  if (chatForm) {
    chatForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      if (!gameUsesChatLlm()) return;
      const text = (chatInput && chatInput.value || "").trim();
      if (!text) return;
      send({ type: "chat", text });
      chatInput.value = "";
    });
  }
  $("btnReady").onclick = () => send({ type: "move", iccs: "ready" });
  $("btnPass").onclick = () => sendMove("pass");
  $("btnScore").onclick = () => sendMove("score");
  $("btnResumeScore").onclick = () => sendMove("resume");
  $("btnClaimDraw").onclick = () => sendMove("claim_draw");
  document.querySelectorAll(".seat button").forEach((btn) => {
    btn.onclick = () => send({ type: "seat", color: btn.dataset.seat, kind: btn.dataset.kind });
  });
  document.querySelectorAll(".seat-engine").forEach((sel) => {
    sel.onchange = () => send({
      type: "seat",
      color: sel.dataset.seatEngine,
      kind: "ai",
      engine: sel.value,
    });
  });

  if (roomId) {
    $("joinCode").value = roomId.toUpperCase();
    connect(() => send({ type: "join", room: roomId, name: nick() }));
  }

  function nick() {
    return ($("nick").value || "棋友").trim() || "棋友";
  }

  function startGame(vs) {
    const active = document.querySelector(".mode-card.active");
    mode = (active && active.dataset.mode) || "jieqi";
    connect(() => {
      const payload = {
        type: "create",
        mode,
        vs,
        color: selectedSeatColor(),
        level: Number(($("level") && $("level").value) || 5),
        name: nick(),
        engine: "auto",
      };
      if (vs === "ai") {
        payload.engine = ($("aiHuman") && $("aiHuman").value) || "auto";
      }
      if (vs === "aivsai") {
        payload.w_engine = $("aiRed").value;
        payload.b_engine = $("aiBlack").value;
        payload.w_level = Number($("levelRed").value);
        payload.b_level = Number($("levelBlack").value);
        payload.engine = payload.w_engine;
      }
      send(payload);
    });
  }

  function joinGame(code) {
    if (!code) {
      lobbyHint.textContent = "请输入房间号";
      return;
    }
    connect(() => send({
      type: "join",
      room: code.toUpperCase(),
      name: nick(),
      color: selectedSeatColor(),
    }));
  }

  let wsWaiters = [];
  function connect(onOpen) {
    if (onOpen) wsWaiters.push(onOpen);
    if (ws && ws.readyState === WebSocket.OPEN) {
      const fns = wsWaiters.splice(0);
      fns.forEach((fn) => fn());
      return;
    }
    if (ws && ws.readyState === WebSocket.CONNECTING) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => {
      const fns = wsWaiters.splice(0);
      fns.forEach((fn) => fn());
    };
    ws.onclose = () => {
      if (table.hidden === false) statusEl.textContent = "连接已断开，请刷新";
    };
    ws.onerror = () => (lobbyHint.textContent = "无法连接服务器");
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "hello" && msg.info) catalog = Object.assign(catalog || {}, msg.info);
      if (msg.type === "error") {
        lobbyHint.textContent = msg.message;
        commentEl.textContent = msg.message;
        return;
      }
      if (msg.type === "joined") {
        role = msg.role;
        roomId = msg.room;
        showTable();
        try {
          const next = new URL(location.href);
          next.searchParams.set("room", msg.room);
          history.replaceState(null, "", next.pathname + next.search);
        } catch (_) {}
        fillShare(msg.room, msg.share_url, msg.lan_share_url);
        if (msg.state) {
          applyState(msg.state);
        } else {
          statusEl.textContent = "正在载入局面…";
        }
        return;
      }
      if (msg.type === "state" || (msg.pieces && msg.seats)) {
        applyState(msg);
        return;
      }
      if (msg.type === "ai_thinking") {
        setChatThinking(true);
        return;
      }
      if (msg.type === "ai_comment") {
        setChatThinking(false);
        const names = msg.game_type === "xiangqi" ? { w: "红方", b: "黑方" } : { w: "白方", b: "黑方" };
        const who = msg.side === "b" ? names.b : names.w;
        const name = msg.engine_name || msg.engine;
        // QUEEN 的解说是一整段英文结构化分析：顶部状态条只放一句摘要，
        // 完整的五段按字段进右侧面板（和棋语同款气泡），不然会被挤成一行。
        // 解析失败也照样进面板，避免整段被塞进单行。
        const isQ = isQueen(msg.engine);
        const sec = isQ ? queenSections(msg.comment) : null;
        if (isQ && msg.comment) {
          queenTalking = true;
          const title = $("chatTitle");
          if (title) title.textContent = name || "QUEEN 国象大模型";
          commentEl.textContent = sec
            ? `${who}/${name}：推荐着法 ${sec.BEST_MOVE || msg.move}`
            : `${who}/${name}：${msg.comment}`.slice(0, 160);
          syncChatBox();
          appendChat("ai", name || "盘面接地模型", msg.comment);
          return;
        }
        commentEl.textContent = `${who}/${name}${msg.fallback ? "（兜底）" : ""}：${msg.comment || msg.move}`;
        if ((msg.engine === "board-llm" || isBoardLlm(msg.engine) ||
          msg.engine === "base-llm" || isBaseLlm(msg.engine)) && msg.comment) {
          appendChat("ai", name || LLM_NAME, msg.comment);
        }
        return;
      }
      if (msg.type === "chat") {
        if (msg.from === "ai") {
          setChatThinking(false);
          appendChat("ai", msg.name || LLM_NAME, msg.text);
        } else {
          appendChat("user", msg.name || "棋友", msg.text);
          if (gameUsesBoardLlm()) setChatThinking(true);
        }
        return;
      }
    };
  }

  function applyState(msg) {
    state = msg;
    showTable();
    try {
      render();
      if (Array.isArray(msg.chat_log) && msg.chat_log.length) {
        renderChatLog(msg.chat_log);
        chatGreeted = true;
        // 刷新/重连时没有 engine 字段，靠文本特征认出 QUEEN 的解说。
        queenTalking = msg.chat_log.some((m) => m && m.from === "ai" && queenSections(m.text));
      } else if (Array.isArray(msg.chat_log) && !(msg.history && msg.history.length)) {
        if (chatLogEl) chatLogEl.innerHTML = "";
        chatGreeted = false;
        queenTalking = false;
      }
      syncChatBox();
    } catch (err) {
      statusEl.textContent = statusText() || "对局进行中";
      commentEl.textContent = "局面刷新出错，请再来一局或刷新";
      console.error(err);
    }
  }

  // 官方国象权重使用下划线标签；本项目象棋/揭棋输出统一为带空格的五字段。
  const QUEEN_FIELDS = [
    ["ANALYSIS", "ANALYSIS", "分析"],
    ["BEST_MOVE", "BEST MOVE", "推荐着法"],
    ["CRITICAL_LINE", "CRITICAL LINE", "关键变例"],
    ["PROMISING_MOVES", "PROMISING MOVES", "候选着法"],
    ["EVALUATION", "EVALUATION", "局面评估"],
  ];

  // 按行首标签把盘面接地的解说切成五段；不是该协议时返回 null。
  function queenSections(text) {
    const src = String(text || "");
    if (!/^\s*ANALYSIS:/.test(src) ||
        !(src.includes("BEST_MOVE:") || src.includes("BEST MOVE:"))) return null;
    const marks = [];
    QUEEN_FIELDS.forEach(([key, label]) => {
      const re = new RegExp("(?:^|\\n)" + label.replace(/ /g, "\\s+") + ":", "g");
      let m;
      while ((m = re.exec(src)) !== null) {
        marks.push({ key, label, at: m.index + (m[0][0] === "\n" ? 1 : 0) });
      }
    });
    if (!marks.length) return null;
    marks.sort((a, b) => a.at - b.at);
    const out = {};
    marks.forEach((mk, i) => {
      const end = i + 1 < marks.length ? marks[i + 1].at : src.length;
      const body = src.slice(mk.at, end).replace(new RegExp("^" + mk.label.replace(/ /g, "\\s+") + ":"), "").trim();
      if (!out[mk.key] || body.length > out[mk.key].length) out[mk.key] = body;
    });
    return out;
  }

  function appendChat(kind, who, text) {
    if (!chatLogEl || !text) return;
    const p = document.createElement("p");
    p.className = "chat-line " + (kind === "ai" ? "ai" : "user");
    const w = document.createElement("span");
    w.className = "who";
    w.textContent = who + "：";
    p.appendChild(w);
    const sec = kind === "ai" ? queenSections(text) : null;
    if (sec) {
      // <p> 里塞块级元素会被浏览器自动闭合，所以每段用 display:block 的 span。
      p.classList.add("queen");
      QUEEN_FIELDS.forEach(([en, _label, zh]) => {
        if (!sec[en]) return;
        const row = document.createElement("span");
        row.className = "queen-field";
        const lab = document.createElement("span");
        lab.className = "queen-label";
        lab.textContent = zh;
        const body = document.createElement("span");
        body.className = "queen-text";
        body.textContent = sec[en];
        row.appendChild(lab);
        row.appendChild(body);
        p.appendChild(row);
      });
    } else {
      p.appendChild(document.createTextNode(text));
    }
    chatLogEl.appendChild(p);
    chatLogEl.scrollTop = chatLogEl.scrollHeight;
  }

  function renderChatLog(items) {
    if (!chatLogEl) return;
    chatLogEl.innerHTML = "";
    (items || []).forEach((m) => appendChat(m.from === "ai" ? "ai" : "user", m.name || (m.from === "ai" ? LLM_NAME : "棋友"), m.text));
  }

  function send(obj) {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      lobbyHint.textContent = "尚未连接";
      return;
    }
    ws.send(JSON.stringify(obj));
  }

  function withRoom(base, room) {
    if (!base || !room) return "";
    try {
      const u = new URL(base, location.origin);
      u.searchParams.set("room", room);
      return u.toString();
    } catch {
      return `${String(base).replace(/\/$/, "")}/?room=${room}`;
    }
  }

  function absUrl(path) {
    if (!path) return location.href;
    try {
      return new URL(path, location.origin).toString();
    } catch {
      return String(path);
    }
  }

  function fillShare(room, share, lanShare) {
    const urls = (catalog && catalog.urls) || {};
    const pubBase = (urls.public && urls.public[0]) || "";
    const lanBase = (urls.local || []).find((u) => u && !u.includes("127.0.0.1")) || (urls.local || [])[0] || "";
    const publicLink = pubBase ? withRoom(pubBase, room) : (share ? absUrl(share) : "");
    const lanLink = lanShare ? absUrl(lanShare) : (lanBase ? withRoom(lanBase, room) : "");
    shareUrl.value = publicLink || lanLink;
    const hint = $("shareLan");
    if (!hint) return;
    if (publicLink && lanLink && publicLink !== lanLink) {
      hint.hidden = false;
      hint.textContent = "SMBU同网段更快：" + lanLink;
    } else {
      hint.hidden = true;
      hint.textContent = "";
    }
  }

  function showTable() {
    lobby.hidden = true;
    table.hidden = false;
    $("btnLobby").hidden = false;
    if (!state) statusEl.textContent = "正在载入局面…";
  }

  function boardSpec() {
    const b = (state && state.board) || { files: 9, ranks: 10 };
    return {
      files: b.files || 9,
      ranks: b.ranks || 10,
      river: b.river !== false,
      palace: b.palace !== false,
      kind: b.kind || ((state && state.game_type) || "xiangqi"),
    };
  }

  function iccsOf(f, r) {
    // 国际象棋着法是 UCI，行号从 1 开始；其余棋种与内部坐标一样从 0 开始。
    const rank = boardSpec().kind === "chess" ? r + 1 : r;
    return FILES[f] + rank;
  }

  function squareCoord(sq) {
    const text = String(sq || "");
    const file = FILES.indexOf(text[0]);
    const digits = (text.slice(1).match(/^\d+/) || [""])[0];
    let rank = digits === "" ? NaN : Number(digits);
    if (boardSpec().kind === "chess") rank -= 1;
    return [file, rank];
  }

  function canMove() {
    if (!state || state.over) return false;
    if (state.game_type === "go" && state.phase === "scoring") {
      const playerSeat = state.seats && state.seats[role];
      return (role === "w" || role === "b") && playerSeat && playerSeat.kind === "human" && playerSeat.occupied;
    }
    const seat = state.seats && state.seats[state.side];
    if (!seat) return false;
    if (seat.kind === "ai") return false;
    if (role === state.side) return true;
    if (!seat.occupied) return true;
    return false;
  }

  function render() {
    if (!state) return;
    mode = state.mode;
    statusEl.textContent = statusText();
    const spec = boardSpec();
    modeBadge.textContent = state.mode_name || mode;
    modeBadge.className = "badge " + (mode === "jieqi" ? "jieqi" : "xiangqi");
    boardEl.classList.toggle("jieqi-board", mode === "jieqi" || mode === "zhencha");
    boardEl.classList.toggle("board-anqi", spec.ranks === 4);
    boardEl.classList.toggle("board-chess", spec.kind === "chess");
    boardEl.classList.toggle("board-go", spec.kind === "go");
    boardEl.classList.toggle("board-gomoku", spec.kind === "gomoku");
    boardEl.style.aspectRatio = `${spec.files} / ${spec.ranks + (spec.kind === "xiangqi" ? 0.15 : 0)}`;
    flipped = role === "b";
    selected = selected;
    drawBoard();
    drawPieces();
    $("seatW").textContent = labelSeat(state.seats.w);
    $("seatB").textContent = labelSeat(state.seats.b);
    const sideNames = sideLabels();
    document.querySelectorAll("[data-seat-label='w']").forEach((el) => { el.textContent = sideNames.w; });
    document.querySelectorAll("[data-seat-label='b']").forEach((el) => { el.textContent = sideNames.b; });
    syncSeatEngine("w");
    syncSeatEngine("b");
    fillShare(state.room, state.share_url, state.lan_share_url);
    roomMeta.textContent = `房间 ${state.room} · 在线 ${state.viewers} · 你是${roleText(role)}`;
    statusEl.textContent = statusText();
    updateTableEngine();
    movesEl.innerHTML = "";
    (state.history || []).forEach((mv, i) => {
      const li = document.createElement("li");
      li.textContent = `${i % 2 === 0 ? sideNames.w : sideNames.b} ${mv}`;
      movesEl.appendChild(li);
    });
    movesEl.scrollTop = movesEl.scrollHeight;
    if (state.pool) {
      poolBox.hidden = false;
      poolEl.textContent = `${sideNames.w} ${fmtPool(state.pool.w)}  |  ${sideNames.b} ${fmtPool(state.pool.b)}`;
    } else poolBox.hidden = true;
    phaseHint.textContent = state.hint || "";
    const lastMoveEl = $("lastMove");
    if (lastMoveEl) lastMoveEl.textContent = formatLastMove();
    $("btnReady").hidden = !(state.phase === "setup" && canMove());
    $("btnPass").hidden = spec.kind !== "go" || state.phase !== "play" || !canMove();
    $("btnScore").hidden = spec.kind !== "go" || state.phase !== "scoring" || !canMove();
    $("btnResumeScore").hidden = spec.kind !== "go" || state.phase !== "scoring" || !canMove();
    $("btnClaimDraw").hidden = spec.kind !== "chess" || !state.draw_claimable || !canMove();
    syncChatBox();
    if (state.banner) commentEl.textContent = state.banner;
    if (state.last_event && state.last_event.flip) {
      const n = (state.names || {})[state.last_event.flip] || state.last_event.flip;
      commentEl.textContent = (state.banner ? state.banner + " · " : "") + `翻开「${n}」`;
    }
  }

  function syncSeatEngine(color) {
    const sel = document.querySelector(`[data-seat-engine="${color}"]`);
    if (!sel || !state || !state.seats) return;
    const want = state.seats[color].engine_id || "auto";
    if (state.engines && sel.dataset.modeKey !== state.mode) {
      fillEngineSelect(sel, state.engines, want);
      sel.dataset.modeKey = state.mode;
    } else if ([...sel.options].some((o) => o.value === want)) {
      sel.value = want;
    }
  }

  function labelSeat(seat) {
    if (seat.kind === "ai") {
      const lv = seat.level === 99 ? "自训练" : (seat.level || "");
      return (seat.name || "AI") + (lv ? ` · ${lv}` : "");
    }
    return seat.occupied ? seat.name : "空位/本机可走";
  }

  function engineName(seat) {
    if (!seat) return "未知引擎";
    const hit = (state.engines || []).find((item) => item.id === seat.engine_id);
    return hit ? hit.name : (seat.name || seat.engine_id || "自动");
  }

  function engineLevel(seat) {
    if (!seat) return "";
    return seat.level === 99 ? "自训练" : (seat.level ? `难度 ${seat.level}` : "自动");
  }

  function engineSummary(color) {
    const seat = state.seats && state.seats[color];
    const label = sideLabels()[color];
    if (!seat) return `${label} 未知`;
    if (seat.kind !== "ai") return `${label} 真人`;
    return `${label} ${engineName(seat)} · ${engineLevel(seat)}`;
  }

  function updateTableEngine() {
    if (!tableEngine || !state || !state.seats) return;
    const w = state.seats.w;
    const b = state.seats.b;
    const bothAi = w && b && w.kind === "ai" && b.kind === "ai";
    const current = state.seats[state.side];
    const currentLabel = sideLabels()[state.side] || state.side;
    if (bothAi) {
      tableEngine.textContent = `机机对战 · ${engineSummary("w")}；${engineSummary("b")} · 当前：${currentLabel} AI 思考中`;
      return;
    }
    const aiColor = w && w.kind === "ai" ? "w" : b && b.kind === "ai" ? "b" : "";
    if (aiColor) {
      tableEngine.textContent = `人机对战 · ${engineSummary(aiColor)}${current && current.kind === "ai" ? " · 正在思考" : ""}`;
      return;
    }
    tableEngine.textContent = `双人对战 · 当前：${currentLabel}`;
  }

  function roleText(r) {
    if (r === "w") return sideLabels().w;
    if (r === "b") return sideLabels().b;
    return "观战";
  }

  function sideLabels() {
    return state && state.game_type === "xiangqi" ? { w: "红方", b: "黑方" } : { w: "白方", b: "黑方" };
  }

  function lobbySideLabels() {
    return gameType === "xiangqi" ? { w: "红方", b: "黑方" } : { w: "白方", b: "黑方" };
  }

  function updateSetupSideLabels() {
    const names = lobbySideLabels();
    document.querySelectorAll("[data-setup-side='w']").forEach((el) => { el.textContent = names.w; });
    document.querySelectorAll("[data-setup-side='b']").forEach((el) => { el.textContent = names.b; });
  }

  function firstSide() {
    return gameType === "go" || gameType === "gomoku" ? "b" : "w";
  }

  function selectedSeatColor() {
    const first = firstSide();
    return $("color").value === "w" ? first : (first === "w" ? "b" : "w");
  }

  function statusText() {
    if (!state) return "正在载入局面…";
    if (state.over) {
      if (state.winner === "draw") return "和棋";
      return (state.winner === "w" ? sideLabels().w : sideLabels().b) + "胜";
    }
    if (state.phase === "setup") return "布阵阶段";
    if (state.phase === "first-flip") return "先手翻子定色";
    if (state.phase === "scoring") return "计分阶段：标记死子后确认";
    const turn = state.side === "w" ? sideLabels().w : sideLabels().b;
    const chk = state.check ? "（将军）" : "";
    const extra = state.actions_left > 1 ? `（本回合余 ${state.actions_left} 步）` : "";
    const seat = state.seats && state.seats[state.side];
    let who = "等待行棋";
    if (seat && seat.kind === "ai") {
      who = "AI 思考中";
    } else if (role === state.side) {
      who = "请行棋";
    } else if (seat && !seat.occupied) {
      who = "等待加入";
    } else if (role !== "spectator") {
      who = "等待对手";
    }
    return `${turn} · ${who}${chk}${extra}`;
  }

  function fmtPool(p) {
    const names = { R: "车", N: "马", B: "相", A: "仕", C: "炮", P: "兵" };
    return Object.entries(p || {})
      .filter(([, n]) => n > 0)
      .map(([k, n]) => `${names[k] || k}${n}`)
      .join(" ");
  }

  function vis(file, rank) {
    const { files, ranks } = boardSpec();
    if (!flipped) return { x: file, y: ranks - 1 - rank };
    return { x: files - 1 - file, y: rank };
  }

  function posStyle(file, rank) {
    const { files, ranks } = boardSpec();
    const v = vis(file, rank);
    const left = ((v.x + 0.5) / files) * 100;
    const top = ((v.y + 0.5) / ranks) * 100;
    return `left:${left}%;top:${top}%;`;
  }

  function pt(file, rank) {
    const v = vis(file, rank);
    return [v.x + 0.5, v.y + 0.5];
  }

  function drawBoard() {
    const spec = boardSpec();
    const { files, ranks, river, palace } = spec;
    const ns = "http://www.w3.org/2000/svg";
    boardEl.innerHTML = "";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("class", "grid-svg");
    svg.setAttribute("viewBox", `0 0 ${files} ${ranks}`);
    svg.setAttribute("preserveAspectRatio", "none");
    const add = (name, attrs) => {
      const el = document.createElementNS(ns, name);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
      svg.appendChild(el);
    };
    if (spec.kind === "chess") {
      for (let r = 0; r < ranks; r++) {
        for (let f = 0; f < files; f++) {
          const v = vis(f, r);
          // Color the square after the perspective transform.  Using the
          // source coordinates makes a black-side board have the wrong
          // checkerboard parity.
          add("rect", { x: v.x, y: v.y, width: 1, height: 1, fill: (v.x + v.y) % 2 ? "#b58863" : "#f0d9b5" });
        }
      }
      boardEl.appendChild(svg);
      return;
    }
    const line = (f1, r1, f2, r2, w = 0.04) => {
      const a = pt(f1, r1), b = pt(f2, r2);
      add("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: "#5c3317", "stroke-width": w });
    };
    const lastF = files - 1, lastR = ranks - 1;
    for (let r = 0; r < ranks; r++) line(0, r, lastF, r);
    if (river && ranks === 10) {
      for (let f = 0; f < files; f++) {
        line(f, 0, f, 4);
        line(f, 5, f, 9);
      }
      line(0, 0, 0, 9, 0.05);
      line(lastF, 0, lastF, 9, 0.05);
    } else {
      for (let f = 0; f < files; f++) line(f, 0, f, lastR);
    }
    if (palace && ranks === 10 && files === 9) {
      line(3, 0, 5, 2);
      line(5, 0, 3, 2);
      line(3, 9, 5, 7);
      line(5, 9, 3, 7);
    }
    if (river && ranks === 10) {
      const riverEl = document.createElementNS(ns, "text");
      const mid = pt(4, 4), mid2 = pt(4, 5);
      riverEl.setAttribute("x", String(files / 2));
      riverEl.setAttribute("y", String((mid[1] + mid2[1]) / 2 + 0.12));
      riverEl.setAttribute("text-anchor", "middle");
      riverEl.setAttribute("fill", "#7a1f1f");
      riverEl.setAttribute("font-size", "0.42");
      riverEl.textContent = flipped ? "漢界    楚河" : "楚河    漢界";
      svg.appendChild(riverEl);
    }
    boardEl.appendChild(svg);
  }

  function legalKeys() {
    return state.legal || [];
  }

  function destsFrom(sel) {
    const map = {};
    legalKeys().forEach((mv) => {
      const [from, dest] = moveParts(mv);
      if (from !== sel) return;
      (map[dest] || (map[dest] = [])).push(mv);
    });
    return map;
  }

  function formatLastMove() {
    const raw = String((state && state.last_move) || "");
    const [from, to] = lastMoveSquares(raw);
    if (from && to && from !== to) return `上一手 ${from} → ${to}`;
    if (to) return `上一手 ${to}`;
    if (raw) return `上一手 ${raw}`;
    return "";
  }

  function lastMoveSquares(raw) {
    const core = String(raw || "").split(":")[0];
    if (!core || ["pass", "score", "resume", "ready", "claim_draw", "resign"].includes(core)) {
      return [null, null];
    }
    if (core.startsWith("toggle") || core.startsWith("dead") || core.startsWith("guess")) {
      return [null, null];
    }
    return moveParts(core);
  }

  function drawLastMove() {
    const spec = boardSpec();
    const [from, to] = lastMoveSquares(state.last_move || "");
    const marks = [];
    if (from && to && from === to) marks.push(["to", to]);
    else {
      if (from) marks.push(["from", from]);
      if (to && to !== from) marks.push(["to", to]);
    }
    marks.forEach(([kind, sq]) => {
      const [f, r] = squareCoord(sq);
      if (f < 0 || Number.isNaN(r) || f >= spec.files || r >= spec.ranks || r < 0) return;
      const el = document.createElement("div");
      el.className = "last-sq " + kind;
      el.style.cssText = posStyle(f, r);
      el.style.width = `${100 / spec.files}%`;
      el.style.height = `${100 / spec.ranks}%`;
      boardEl.appendChild(el);
    });
  }

  function drawPieces() {
    const spec = boardSpec();
    drawLastMove();
    const [from, to] = lastMoveSquares(state.last_move || "");
    (state.pieces || []).forEach((p) => {
      const el = document.createElement("div");
      const color = p.color === "w" ? "red" : "black";
      el.className = `piece ${color}${p.dark ? " dark" : ""}${p.super ? " super" : ""}${p.dead ? " dead" : ""}`;
      if (!p.dark && spec.kind !== "go" && spec.kind !== "gomoku") {
        el.textContent = spec.kind === "chess" ? (CHESS_SYMBOLS[p.code] || p.name) : p.name;
      }
      el.style.cssText = posStyle(p.file, p.rank);
      if (spec.ranks === 4) {
        el.style.width = "11.5%";
        el.style.height = "22%";
      } else if (spec.kind === "go" || spec.kind === "gomoku") {
        const diameter = Math.min(10.4, 78 / spec.files);
        el.style.width = `${diameter}%`;
        el.style.height = `${diameter * spec.files / spec.ranks}%`;
      } else if (spec.kind === "chess") {
        el.style.width = "11.5%";
        el.style.height = "11.5%";
      }
      const sq = iccsOf(p.file, p.rank);
      if (selected && selected === sq) el.classList.add("selected");
      if (sq === from || sq === to) el.classList.add("last");
      el.onclick = (ev) => {
        ev.stopPropagation();
        onClickSquare(p.file, p.rank);
      };
      boardEl.appendChild(el);
    });
    if (selected) {
      const dmap = destsFrom(selected);
      Object.keys(dmap).forEach((dest) => {
        const [f, r] = squareCoord(dest);
        if (f < 0 || Number.isNaN(r)) return;
        const mark = document.createElement("div");
        const occ = (state.pieces || []).some((p) => p.file === f && p.rank === r);
        mark.className = "marker" + (occ ? " cap" : "");
        mark.style.cssText = posStyle(f, r);
        boardEl.appendChild(mark);
      });
    }
    boardEl.onclick = (ev) => {
      if (ev.target !== boardEl && !ev.target.classList.contains("grid-svg") && ev.target.tagName !== "line" && ev.target.tagName !== "svg" && ev.target.tagName !== "rect" && ev.target.tagName !== "text") {
        return;
      }
      const spec2 = boardSpec();
      const rect = boardEl.getBoundingClientRect();
      const px = (ev.clientX - rect.left) / rect.width;
      const py = (ev.clientY - rect.top) / rect.height;
      let vx = Math.round(px * spec2.files - 0.5);
      let vy = Math.round(py * spec2.ranks - 0.5);
      vx = Math.max(0, Math.min(spec2.files - 1, vx));
      vy = Math.max(0, Math.min(spec2.ranks - 1, vy));
      const file = flipped ? spec2.files - 1 - vx : vx;
      const rank = flipped ? vy : spec2.ranks - 1 - vy;
      onClickSquare(file, rank);
    };
  }

  function onClickSquare(file, rank) {
    if (!canMove()) return;
    const sq = iccsOf(file, rank);
    if (state.phase === "scoring" && boardSpec().kind === "go") {
      const deadMove = `dead:${sq}`;
      if ((state.legal || []).includes(deadMove)) sendMove(deadMove);
      return;
    }
    if (state.phase === "setup") {
      const tog = `toggle:${sq}`;
      if ((state.legal || []).includes(tog)) {
        send({ type: "move", iccs: tog });
        beep();
      }
      return;
    }
    const flipMv = pointMove(sq);
    const legal = state.legal || [];
    if (!selected && legal.some((m) => m.split(":")[0] === flipMv)) {
      send({ type: "move", iccs: flipMv });
      beep();
      return;
    }
    if (selected) {
      const dmap = destsFrom(selected);
      const cands = dmap[sq] || [];
      if (cands.length === 1) {
        sendMove(cands[0]);
        selected = null;
        return;
      }
      if (cands.length > 1) {
        pickMove(cands);
        return;
      }
    }
    const mine = (state.pieces || []).find((p) => p.file === file && p.rank === rank && p.color === state.side);
    if (mine) {
      selected = sq;
      render();
    } else {
      selected = null;
      render();
    }
  }

  function sendMove(iccs) {
    send({ type: "move", iccs });
    selected = null;
    pendingDest = null;
    beep();
  }

  function filesForBoard() {
    return "abcdefghijklmnopqrs";
  }

  function pointMove(sq) {
    const kind = boardSpec().kind;
    return kind === "go" || kind === "gomoku" ? `${sq}-${sq}` : sq + sq;
  }

  function moveParts(move) {
    const core = String(move || "").split(":")[0];
    if (core.includes("-")) {
      const p = core.split("-");
      return [p[0] || "", p[1] || ""];
    }
    return [core.slice(0, 2), core.slice(2, 4)];
  }

  function pickMove(cands) {
    const chessPromotions = boardSpec().kind === "chess" &&
      cands.filter((mv) => /^[a-h][1-8][a-h][18][qrbn]$/.test(String(mv).split(":")[0]));
    if (chessPromotions && chessPromotions.length === cands.length) {
      const labels = { q: "后", r: "车", b: "象", n: "马" };
      $("pickTitle").textContent = "选择升变棋子";
      const box = $("pickBtns");
      box.innerHTML = "";
      chessPromotions.forEach((mv) => {
        const btn = document.createElement("button");
        const promotion = String(mv).slice(-1);
        btn.textContent = labels[promotion] || promotion.toUpperCase();
        btn.onclick = () => {
          $("pickModal").hidden = true;
          sendMove(mv);
        };
        box.appendChild(btn);
      });
      $("pickModal").hidden = false;
      return;
    }
    const types = [...new Set(cands.map((c) => (c.split(":")[1] || "")))];
    const needGuess = cands.some((c) => c.split(":").length >= 3);
    const title = needGuess && types.length <= 1 ? "猜对方暗子真身" : "选择伪装兵种";
    $("pickTitle").textContent = title;
    const box = $("pickBtns");
    box.innerHTML = "";
    const firstKey = needGuess && types.length === 1 ? 2 : 1;
    const keys = [...new Set(cands.map((c) => c.split(":")[firstKey] || c.split(":")[1]))];
    keys.forEach((k) => {
      const btn = document.createElement("button");
      btn.textContent = (firstKey === 2 ? GUESS_NAMES : SIM_NAMES)[k] || k;
      btn.onclick = () => {
        const next = cands.filter((c) => (c.split(":")[firstKey] || c.split(":")[1]) === k);
        $("pickModal").hidden = true;
        if (next.length === 1) sendMove(next[0]);
        else if (next.length > 1 && firstKey === 1) {
          const gtitle = "猜对方暗子真身";
          $("pickTitle").textContent = gtitle;
          box.innerHTML = "";
          const guesses = [...new Set(next.map((c) => c.split(":")[2]))];
          guesses.forEach((g) => {
            const b2 = document.createElement("button");
            b2.textContent = GUESS_NAMES[g] || g;
            b2.onclick = () => {
              $("pickModal").hidden = true;
              const hit = next.find((c) => c.split(":")[2] === g);
              if (hit) sendMove(hit);
            };
            box.appendChild(b2);
          });
          $("pickModal").hidden = false;
        } else sendMove(next[0]);
      };
      box.appendChild(btn);
    });
    $("pickModal").hidden = false;
  }

  function beep() {
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.frequency.value = 520;
      o.connect(g);
      g.connect(ctx.destination);
      g.gain.value = 0.04;
      o.start();
      o.stop(ctx.currentTime + 0.07);
    } catch (_) {}
  }
})();
