import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time
import pandas as pd

from snake_env import SnakeEnv
from agents import QLearningAgent, SARSAAgent, DoubleQLearningAgent
from train import train_agent, smooth, run_episode_visual

# ── Helpers (defined first) ───────────────────────────────────────────────────
def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')
    return [int(hex_color[i:i+2], 16) / 255 for i in (0, 2, 4)]

def render_grid(frame, grid_size, title, body_color, game_over=False):
    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d2e")
    img = np.zeros((*frame.shape, 3))
    color_map = {
        0: [0.10, 0.11, 0.18],
        1: hex_to_rgb(body_color),
        2: [1.0, 1.0, 1.0],
        3: [1.0, 0.84, 0.0],
    }
    for val, rgb in color_map.items():
        img[frame == val] = rgb

    # Dim the image on game over
    if game_over:
        img = img * 0.35

    ax.imshow(img, interpolation='nearest')
    ax.set_xticks(np.arange(-0.5, grid_size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid_size, 1), minor=True)
    ax.grid(which='minor', color='#0e1117', linewidth=1.5)
    ax.tick_params(which='both', bottom=False, left=False,
                   labelbottom=False, labelleft=False)

    score = int(np.sum(frame == 1) + np.sum(frame == 2) - 1)

    if game_over:
        ax.text(grid_size / 2, grid_size / 2, "💀 GAME OVER",
                ha='center', va='center', fontsize=14, fontweight='bold',
                color='red',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#0e1117', alpha=0.85, edgecolor='red'))
        ax.set_title(f"{title}  |  Final Score: {score}", color='red', fontsize=10, pad=6)
    else:
        ax.set_title(f"{title}  |  Score: {score}", color='white', fontsize=10, pad=6)

    plt.tight_layout(pad=0.5)
    return fig

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Snake RL Lab",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.metric-card {
    background: linear-gradient(135deg, #1e2130, #252840);
    border-radius: 12px; padding: 16px 20px;
    border: 1px solid #2e3250; text-align: center;
    margin-bottom: 8px;
}
.metric-value { font-size: 2rem; font-weight: 700; margin: 4px 0; }
.metric-label { font-size: 0.78rem; color: #888; text-transform: uppercase; letter-spacing: 1px; }
.section-title {
    font-size: 1.2rem; font-weight: 700;
    margin: 24px 0 12px 0; padding-bottom: 6px;
    border-bottom: 2px solid #2e3250;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🐍 Snake RL Lab")
    st.markdown("---")
    st.markdown("### Training Config")
    episodes  = st.slider("Episodes", 200, 3000, 800, 100)
    grid_size = st.select_slider("Grid Size", options=[8, 10, 12], value=10)

    st.markdown("### Hyperparameters")
    alpha         = st.slider("Learning Rate (α)", 0.01, 0.5, 0.1, 0.01)
    gamma         = st.slider("Discount Factor (γ)", 0.8, 0.999, 0.95, 0.005)
    epsilon_decay = st.slider("Epsilon Decay", 0.990, 0.999, 0.995, 0.001)

    st.markdown("### Algorithms")
    use_qlearn = st.checkbox("Q-Learning",       value=True)
    use_sarsa  = st.checkbox("SARSA",             value=True)
    use_double = st.checkbox("Double Q-Learning", value=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding:20px 0 10px 0;'>
    <h1 style='font-size:2.6rem; margin:0;'>🐍 Snake RL Comparison Lab</h1>
    <p style='color:#888; font-size:1rem; margin-top:8px;'>
        Q-Learning &nbsp;·&nbsp; SARSA &nbsp;·&nbsp; Double Q-Learning &nbsp;—&nbsp; trained on a custom Snake environment
    </p>
</div>
""", unsafe_allow_html=True)

# ── Algorithm info cards ──────────────────────────────────────────────────────
st.markdown("---")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""<div class='metric-card'>
        <div style='font-size:1.4rem;'>🟢</div>
        <div style='font-size:1rem; font-weight:700; margin:6px 0 4px;'>Q-Learning</div>
        <div style='color:#aaa; font-size:0.82rem;'>Off-policy TD. Learns optimal policy using max over next state. Can overestimate Q-values.</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown("""<div class='metric-card'>
        <div style='font-size:1.4rem;'>🔵</div>
        <div style='font-size:1rem; font-weight:700; margin:6px 0 4px;'>SARSA</div>
        <div style='color:#aaa; font-size:0.82rem;'>On-policy TD. Updates using the action actually taken. More conservative near danger.</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown("""<div class='metric-card'>
        <div style='font-size:1.4rem;'>🔴</div>
        <div style='font-size:1rem; font-weight:700; margin:6px 0 4px;'>Double Q-Learning</div>
        <div style='color:#aaa; font-size:0.82rem;'>Two Q-tables decouple selection from evaluation. Reduces overestimation bias.</div>
    </div>""", unsafe_allow_html=True)

ALGO_COLORS = {
    "Q-Learning":       "#4CAF50",
    "SARSA":            "#2196F3",
    "Double Q-Learning":"#FF5722",
}

# ── Train button on main screen ───────────────────────────────────────────────
st.markdown("---")
tb_col1, tb_col2, tb_col3 = st.columns([1, 2, 1])
with tb_col2:
    st.markdown("""
    <div style='text-align:center; color:#aaa; font-size:0.9rem; margin-bottom:8px;'>
        Configure hyperparameters in the sidebar, then hit Train
    </div>""", unsafe_allow_html=True)
    train_btn = st.button("🚀 Train Agents", use_container_width=True, type="primary")

# ── Training ──────────────────────────────────────────────────────────────────
if train_btn:
    selected = []
    if use_qlearn: selected.append(("Q-Learning",        QLearningAgent))
    if use_sarsa:  selected.append(("SARSA",              SARSAAgent))
    if use_double: selected.append(("Double Q-Learning",  DoubleQLearningAgent))

    if not selected:
        st.warning("Select at least one algorithm.")
        st.stop()

    results = {}
    st.markdown("---")
    st.markdown("### 🏋️ Training Progress")

    for name, AgentClass in selected:
        agent = AgentClass(
            alpha=alpha, gamma=gamma,
            epsilon=1.0, epsilon_min=0.01,
            epsilon_decay=epsilon_decay
        )
        prog  = st.progress(0, text=f"Training {name}...")
        info  = st.empty()

        def make_cb(bar, txt, total, n=name):
            def cb(ep, reward, score):
                bar.progress(ep / total, text=f"Training {n}... {ep}/{total}")
                txt.markdown(f"<small>Episode {ep} | Reward: {reward:.1f} | Score: {score}</small>",
                             unsafe_allow_html=True)
            return cb

        res = train_agent(agent, episodes=episodes, grid_size=grid_size,
                          callback=make_cb(prog, info, episodes))
        results[name] = {**res, "color": ALGO_COLORS[name]}
        prog.progress(1.0, text=f"✅ {name} complete")
        info.empty()

    st.session_state["results"]   = results
    st.session_state["grid_size"] = grid_size
    st.session_state["episodes"]  = episodes

# ── Results ───────────────────────────────────────────────────────────────────
if "results" in st.session_state:
    results   = st.session_state["results"]
    grid_size = st.session_state["grid_size"]
    episodes  = st.session_state["episodes"]

    st.markdown("---")
    st.markdown("## 🎮 Watch Trained Agents Play")
    st.markdown("See all trained agents play simultaneously, then compare their performance below.")


    play_col, _ = st.columns([1, 3])
    with play_col:
        play_speed = st.slider("Speed (ms per frame)", 50, 400, 120, 10)
        play_btn   = st.button("▶️ Play All Agents", use_container_width=True, type="primary")

    if play_btn:
        # Collect frames for all agents
        all_frames  = {}
        all_scores  = {}
        all_deaths  = {}
        for name, res in results.items():
            frames, score, death = run_episode_visual(res["agent"], grid_size)
            all_frames[name] = frames
            all_scores[name] = score
            all_deaths[name] = death

        max_frames  = max(len(f) for f in all_frames.values())
        agent_names = list(all_frames.keys())
        finished    = {n: False for n in agent_names}

        death_icons = {"wall": "🧱 Hit Wall", "self": "🐍 Hit Itself", "timeout": "⏱️ Timeout"}

        score_placeholders = {}
        game_placeholders  = {}

        # Game columns + rules panel side by side
        game_area, rules_panel = st.columns([3, 1])

        with rules_panel:
            st.markdown("""
            <div style='background:#1a1d2e; border:1px solid #2e3250; border-radius:10px; padding:14px 16px;'>
                <div style='font-size:0.95rem; font-weight:700; color:white; margin-bottom:10px;'>📋 Game Rules</div>
                <div style='font-size:0.82rem; line-height:2;'>
                    🍎 Eat food<br>
                    <span style='color:#4CAF50; font-weight:700;'>+10 reward</span><br><br>
                    🧱 Hit wall<br>
                    <span style='color:#ff6b6b; font-weight:700;'>−10 · episode ends</span><br><br>
                    🐍 Hit itself<br>
                    <span style='color:#ff6b6b; font-weight:700;'>−10 · episode ends</span><br><br>
                    ➡️ Move toward food<br>
                    <span style='color:#aaa; font-weight:700;'>+0.1 reward</span><br><br>
                    ⏱️ Too many steps<br>
                    <span style='color:#ff6b6b; font-weight:700;'>episode ends</span>
                </div>
                <hr style='border-color:#2e3250; margin:12px 0;'>
                <div style='font-size:0.82rem; line-height:2; color:#aaa;'>
                    ⬜ Head = White<br>
                    🟩 Body = Colored<br>
                    🟨 Food = Gold
                </div>
            </div>
            """, unsafe_allow_html=True)

        with game_area:
            score_row = st.columns(len(agent_names))
            for i, name in enumerate(agent_names):
                with score_row[i]:
                    score_placeholders[name] = st.empty()

            game_row = st.columns(len(agent_names))
            for i, name in enumerate(agent_names):
                with game_row[i]:
                    game_placeholders[name] = st.empty()

        for fi in range(max_frames):
            for name in agent_names:
                frames    = all_frames[name]
                is_done   = fi >= len(frames) - 1
                frame     = frames[min(fi, len(frames) - 1)]
                color     = results[name]["color"]

                if is_done and not finished[name]:
                    finished[name] = True

                fig = render_grid(frame, grid_size, name, color, game_over=finished[name])
                game_placeholders[name].pyplot(fig)
                plt.close(fig)

                cur_score = int(np.sum(frame == 1) + np.sum(frame == 2) - 1)

                if finished[name]:
                    death_label = death_icons.get(all_deaths[name], "💀 Dead")
                    score_placeholders[name].markdown(
                        f"<div class='metric-card'>"
                        f"<div style='color:{color}; font-weight:700;'>{name}</div>"
                        f"<div class='metric-value' style='color:red;'>{cur_score}</div>"
                        f"<div class='metric-label'>Final Score</div>"
                        f"<div style='color:#ff6b6b; font-size:0.85rem; margin-top:6px;'>{death_label}</div>"
                        f"<div style='color:#888; font-size:0.75rem;'>Penalty: -10</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                else:
                    score_placeholders[name].markdown(
                        f"<div class='metric-card'>"
                        f"<div style='color:{color}; font-weight:700;'>{name}</div>"
                        f"<div class='metric-value' style='color:{color};'>{cur_score}</div>"
                        f"<div class='metric-label'>Score</div>"
                        f"<div style='color:#4CAF50; font-size:0.8rem; margin-top:6px;'>▶ Playing</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

            time.sleep(play_speed / 1000)

    # ── Performance summary ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 📊 Performance Analysis")

    st.markdown("<div class='section-title'>🏆 Summary Metrics</div>", unsafe_allow_html=True)
    cols = st.columns(len(results))
    for i, (name, res) in enumerate(results.items()):
        with cols[i]:
            avg_score  = np.mean(res["scores"][-100:])
            max_score  = max(res["scores"])
            avg_reward = np.mean(res["rewards"][-100:])
            st.markdown(f"""
            <div class='metric-card'>
                <div style='color:{res["color"]}; font-size:1rem; font-weight:700;'>{name}</div>
                <div class='metric-value' style='color:{res["color"]};'>{avg_score:.1f}</div>
                <div class='metric-label'>Avg Score (last 100)</div>
                <hr style='border-color:#2e3250; margin:10px 0;'>
                <div style='display:flex; justify-content:space-around;'>
                    <div><div style='font-size:1.1rem; font-weight:700;'>{max_score}</div>
                         <div class='metric-label'>Best</div></div>
                    <div><div style='font-size:1.1rem; font-weight:700;'>{avg_reward:.1f}</div>
                         <div class='metric-label'>Avg Reward</div></div>
                    <div><div style='font-size:1.1rem; font-weight:700;'>{res["q_table_size"]}</div>
                         <div class='metric-label'>Q-States</div></div>
                </div>
            </div>""", unsafe_allow_html=True)

    # ── Learning curves ───────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>📈 Learning Curves</div>", unsafe_allow_html=True)
    tab1, tab2, tab3, tab4 = st.tabs(["📦 Reward", "🍎 Score", "👣 Steps", "🎲 Epsilon"])

    def make_plot(key, ylabel, title, w=30):
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor("#0e1117")
        ax.set_facecolor("#1a1d2e")
        for name, res in results.items():
            raw = res[key]
            sm  = smooth(raw, w)
            ax.plot(raw, alpha=0.12, color=res["color"])
            ax.plot(np.linspace(0, len(raw), len(sm)), sm,
                    color=res["color"], linewidth=2, label=name)
        ax.set_xlabel("Episode", color="#aaa")
        ax.set_ylabel(ylabel, color="#aaa")
        ax.set_title(title, color="white", fontsize=12)
        ax.tick_params(colors="#aaa")
        ax.spines[:].set_color("#2e3250")
        ax.legend(facecolor="#1a1d2e", labelcolor="white")
        ax.grid(alpha=0.1)
        plt.tight_layout()
        return fig

    with tab1: st.pyplot(make_plot("rewards", "Total Reward", "Total Reward per Episode"))
    with tab2: st.pyplot(make_plot("scores",  "Score",        "Score per Episode"))
    with tab3: st.pyplot(make_plot("steps",   "Steps",        "Steps per Episode"))
    with tab4:
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor("#0e1117")
        ax.set_facecolor("#1a1d2e")
        for name, res in results.items():
            ax.plot(res["epsilons"], color=res["color"], linewidth=2, label=name)
        ax.set_xlabel("Episode", color="#aaa")
        ax.set_ylabel("Epsilon", color="#aaa")
        ax.set_title("Exploration Rate (ε) Decay", color="white", fontsize=12)
        ax.tick_params(colors="#aaa")
        ax.spines[:].set_color("#2e3250")
        ax.legend(facecolor="#1a1d2e", labelcolor="white")
        ax.grid(alpha=0.1)
        plt.tight_layout()
        st.pyplot(fig)

    # ── Convergence + bar chart ───────────────────────────────────────────────
    st.markdown("<div class='section-title'>🔬 Convergence Analysis</div>", unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.patch.set_facecolor("#0e1117")

    ax = axes[0]
    ax.set_facecolor("#1a1d2e")
    w = max(20, episodes // 50)
    for name, res in results.items():
        sm = smooth(res["scores"], w)
        ax.plot(np.linspace(0, episodes, len(sm)), sm,
                color=res["color"], linewidth=2.5, label=name)
    ax.set_title("Smoothed Score Over Training", color="white")
    ax.set_xlabel("Episode", color="#aaa")
    ax.set_ylabel("Score", color="#aaa")
    ax.tick_params(colors="#aaa")
    ax.spines[:].set_color("#2e3250")
    ax.legend(facecolor="#1a1d2e", labelcolor="white")
    ax.grid(alpha=0.1)

    ax2 = axes[1]
    ax2.set_facecolor("#1a1d2e")
    names  = list(results.keys())
    avgs   = [np.mean(results[n]["scores"][-100:]) for n in names]
    colors = [results[n]["color"] for n in names]
    bars   = ax2.bar(names, avgs, color=colors, width=0.5, edgecolor="#0e1117", linewidth=1.5)
    for bar, val in zip(bars, avgs):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                 f"{val:.2f}", ha='center', va='bottom', color='white', fontsize=11, fontweight='bold')
    ax2.set_title("Avg Score — Last 100 Episodes", color="white")
    ax2.set_ylabel("Score", color="#aaa")
    ax2.tick_params(colors="#aaa")
    ax2.spines[:].set_color("#2e3250")
    ax2.grid(axis='y', alpha=0.1)
    plt.tight_layout()
    st.pyplot(fig)

    # ── Q-value distribution ──────────────────────────────────────────────────
    st.markdown("<div class='section-title'>🧠 Q-Value Distribution</div>", unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d2e")
    for name, res in results.items():
        all_q = np.concatenate([v for v in res["agent"].Q.values()])
        ax.hist(all_q, bins=60, alpha=0.5, color=res["color"], label=name, density=True)
    ax.set_title("Q-Value Distribution (shows overestimation in Q-Learning vs Double Q-Learning)", color="white")
    ax.set_xlabel("Q-Value", color="#aaa")
    ax.set_ylabel("Density", color="#aaa")
    ax.tick_params(colors="#aaa")
    ax.spines[:].set_color("#2e3250")
    ax.legend(facecolor="#1a1d2e", labelcolor="white")
    ax.grid(alpha=0.1)
    plt.tight_layout()
    st.pyplot(fig)

    # ── Comparison table ──────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>📋 Algorithm Comparison Table</div>", unsafe_allow_html=True)
    rows = []
    for name, res in results.items():
        rows.append({
            "Algorithm":             name,
            "Avg Score (last 100)":  f"{np.mean(res['scores'][-100:]):.2f}",
            "Best Score":            max(res["scores"]),
            "Avg Reward (last 100)": f"{np.mean(res['rewards'][-100:]):.2f}",
            "Q-Table States":        res["q_table_size"],
            "Policy Type":           "On-policy" if name == "SARSA" else "Off-policy",
            "Bias Correction":       "✅" if name == "Double Q-Learning" else "❌",
        })
    st.dataframe(pd.DataFrame(rows).set_index("Algorithm"), use_container_width=True)

    # ── Theory ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 📚 Theory & Key Takeaways")

    th1, th2 = st.columns(2)
    with th1:
        st.markdown("""
**Update Rules:**
```
Q-Learning:
Q(s,a) ← Q(s,a) + α · [r + γ · max_a' Q(s',a') − Q(s,a)]

SARSA:
Q(s,a) ← Q(s,a) + α · [r + γ · Q(s', a') − Q(s,a)]
         where a' is the actual next action taken

Double Q-Learning:
Q₁(s,a) ← Q₁(s,a) + α · [r + γ · Q₂(s', argmax Q₁(s',·)) − Q₁(s,a)]
```

**State Representation (11 bits):**
```
[danger_straight, danger_right, danger_left,   ← 3 bits
 direction (0-3),                               ← 1 value
 food_up, food_down, food_left, food_right]     ← 4 bits
```
Total possible states: ~2048 — small enough for tabular RL.

**Action Space:**
```
0 → Go straight
1 → Turn right (relative)
2 → Turn left  (relative)
```
        """)

    with th2:
        st.markdown("""
**Q-Learning — Off-Policy**
Uses the greedy max over next state regardless of what action the agent actually takes.
This makes it learn the *optimal* policy faster, but the max operator causes it to
*overestimate* Q-values, especially in noisy reward environments like Snake near food.

**SARSA — On-Policy**
Updates using the action the agent *actually* took next (following the same ε-greedy policy).
This makes it more conservative — it "feels" the cost of exploration and tends to stay
safer near walls. Slower to converge but more stable during training.

**Double Q-Learning — Bias Correction**
Splits Q into two tables: Q₁ selects the best action, Q₂ evaluates it.
This decoupling prevents the same table from both picking and scoring an action,
which is the root cause of overestimation in standard Q-Learning.
Result: more accurate Q-values, especially in later training stages.

**Exploration: ε-Greedy Decay**
All agents start with ε=1.0 (fully random) and decay each episode.
Early episodes = explore freely. Later episodes = exploit learned policy.
The decay rate controls how fast the agent "commits" to what it learned.

**Reward Shaping**
The small +0.1 distance reward guides the agent toward food during early training
when it rarely reaches food by chance. Without it, learning is much slower.
        """)

    st.markdown("---")
    st.markdown("### 🔑 What to Look For in the Charts")
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown("""
<div class='metric-card'>
<div style='font-weight:700; margin-bottom:8px;'>📈 Reward Curve</div>
<div style='color:#aaa; font-size:0.85rem; line-height:1.7;'>
Should trend upward over episodes. A flat or noisy curve means the agent is still exploring.
Q-Learning typically rises faster early on. SARSA rises slower but more smoothly.
Double Q-Learning may start slower but stabilizes best.
</div>
</div>""", unsafe_allow_html=True)
    with k2:
        st.markdown("""
<div class='metric-card'>
<div style='font-weight:700; margin-bottom:8px;'>🧠 Q-Value Distribution</div>
<div style='color:#aaa; font-size:0.85rem; line-height:1.7;'>
Q-Learning's distribution will be shifted right (higher values) due to overestimation.
Double Q-Learning's distribution should be tighter and more centered.
SARSA sits in between — on-policy keeps values grounded.
</div>
</div>""", unsafe_allow_html=True)
    with k3:
        st.markdown("""
<div class='metric-card'>
<div style='font-weight:700; margin-bottom:8px;'>👣 Steps per Episode</div>
<div style='color:#aaa; font-size:0.85rem; line-height:1.7;'>
More steps = agent surviving longer = better policy.
Early episodes are short (agent dies fast). As training progresses,
steps increase as the agent learns to avoid walls and navigate toward food.
</div>
</div>""", unsafe_allow_html=True)
