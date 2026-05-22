# -*- coding: utf-8 -*-
"""
Generate POST Contact Center RL Report v1.9 -- Rich PDF with embedded notebook plots.
v1.9 adds: Optuna+BotBiased (4-model comparison), Production Deployment architecture.
"""
import json, base64, os, tempfile, shutil
from pathlib import Path
from fpdf import FPDF

NOTEBOOK = Path(__file__).parent / "4Chatbot_RL_Analysis.ipynb"
OUT_PDF  = Path(__file__).parent / "POST_Contact_Center_RL_Report_v1.9.pdf"

# ── Map cell IDs to descriptive labels (20 plots total) ──
PLOT_CELLS = {
    "22e4c837":  "fig_eda_dashboard",
    "9b85a755":  "fig_time_metrics",
    "2d51720f":  "fig_heatmaps",
    "389fccb0":  "fig_bot_resolution",
    "11f34c47":  "fig_policy_comparison",
    "62cf529b":  "fig_episode_trace",
    "e561c666":  "fig_simulation",
    "abd9bfff":  "fig_critical_window",
    "30280ae7":  "fig_schematic",
    "56e42396":  "fig_impact_dashboard",
    "c4ca2c20":  "fig_eval_profile",
    "159f9b78":  "fig_routing_eval",
    "c9242670":  "fig_caller_criteria",
    "9e8b8a43":  "fig_caller_criteria2",
    "f061f608":  "fig_reward_shaping",
    "5a60402a":  "fig_episode_diagnostics",
    "83d37c7a":  "fig_optuna",
    "2470ab28":  "fig_3model_comparison",
    # v1.9 NEW
    "bb_optuna_plot":      "fig_4model_comparison",
    "part20_arch_diagram": "fig_prod_architecture",
}


def extract_images(nb_path, tmp_dir):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    images = {}
    for cell in nb.get("cells", []):
        cell_id = cell.get("id", "")
        label = PLOT_CELLS.get(cell_id)
        if not label:
            continue
        for out in cell.get("outputs", []):
            if "data" in out and "image/png" in out["data"]:
                png_b64 = out["data"]["image/png"]
                if isinstance(png_b64, list):
                    png_b64 = "".join(png_b64)
                png_bytes = base64.b64decode(png_b64)
                img_path = os.path.join(tmp_dir, f"{label}.png")
                with open(img_path, "wb") as img_f:
                    img_f.write(png_bytes)
                images[label] = img_path
                break
    return images


class ReportPDF(FPDF):
    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=20)

    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 100, 100)
            self.cell(0, 5, "POST Contact Center - RL Case Routing Report v1.9", align="C")
            self.set_text_color(0, 0, 0)
            self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, "Moataz Mansour - CAS Advanced Machine Learning 2026", align="L")
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="R")
        self.set_text_color(0, 0, 0)

    def colored_header(self, text):
        self.set_fill_color(56, 132, 187)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 14)
        self.cell(0, 10, f"  {text}", fill=True, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.ln(4)

    def sub_title(self, text):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(56, 132, 187)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.ln(1)

    def body(self, txt):
        self.set_font("Helvetica", "", 9.5)
        self.multi_cell(0, 5, txt)
        self.ln(2)

    def bold_body(self, txt):
        self.set_font("Helvetica", "B", 9.5)
        self.multi_cell(0, 5, txt)
        self.ln(1)

    def add_image_safe(self, images, key, w=None):
        if key not in images:
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(150, 150, 150)
            self.cell(0, 8, f"[Plot: {key} - run notebook to generate]",
                      new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(0, 0, 0)
            return
        img_w = w or (self.w - 20)
        if self.get_y() + 90 > self.h - 20:
            self.add_page()
        self.image(images[key], x=10, w=img_w)
        self.ln(4)

    def table(self, headers, data, col_widths=None):
        if col_widths is None:
            w = (self.w - 20) / len(headers)
            col_widths = [w] * len(headers)
        needed = 7 * (len(data) + 1) + 5
        if self.get_y() + needed > self.h - 25:
            self.add_page()
        self.set_font("Helvetica", "B", 8)
        self.set_fill_color(56, 132, 187)
        self.set_text_color(255, 255, 255)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 7, h, border=1, fill=True, align="C")
        self.ln()
        self.set_text_color(0, 0, 0)
        self.set_font("Helvetica", "", 8)
        fill = False
        for row in data:
            if self.get_y() + 7 > self.h - 25:
                self.add_page()
                self.set_font("Helvetica", "B", 8)
                self.set_fill_color(56, 132, 187)
                self.set_text_color(255, 255, 255)
                for i, h in enumerate(headers):
                    self.cell(col_widths[i], 7, h, border=1, fill=True, align="C")
                self.ln()
                self.set_text_color(0, 0, 0)
                self.set_font("Helvetica", "", 8)
            if fill:
                self.set_fill_color(240, 245, 250)
            for i, cell_text in enumerate(row):
                self.cell(col_widths[i], 7, str(cell_text), border=1, fill=fill, align="C")
            self.ln()
            fill = not fill
        self.ln(3)


def build_report(images):
    pdf = ReportPDF()
    pdf.alias_nb_pages()

    # ═══════════ TITLE PAGE ═══════════
    pdf.add_page()
    pdf.ln(10)
    pdf.set_fill_color(56, 132, 187)
    pdf.rect(0, 30, 210, 55, "F")
    pdf.set_y(35)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 15, "Reinforcement Learning for", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 15, "POST Contact Center Routing", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 13)
    pdf.cell(0, 10, "DQN + Reward Shaping + Optuna HPO + Curriculum Learning",
             align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 11)
    pdf.cell(0, 8, "From Simulation to Production Deployment | Unified Notebook v1.9",
             align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(30)
    pdf.set_font("Helvetica", "", 12)
    for line in ["CAS Advanced Machine Learning - Module 6 Project",
                 "Moataz Mansour", "May 2026"]:
        pdf.cell(0, 10, line, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(15)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Version History", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for v in [
        "v1.0 - Initial DQN with 5 actions, ContactCenterEnv",
        "v1.1 - Bot-Biased DQN + reward shaping experiments",
        "v1.2 - Real data evaluation (50K sample, confusion matrices)",
        "v1.3 - KPI framework + simulation dashboards",
        "v1.4 - Optuna HPO + 3-model comparison",
        "v1.5 - HP summary table (dynamic)",
        "v1.6 - First PDF report",
        "v1.7 - Comprehensive README rewrite",
        "v1.8 - UNIFIED: Course alignment + MDP theory + Save/Load + Multi-Run",
        "v1.9 - Optuna+BotBiased (4-model) + Production Deployment Architecture",
    ]:
        pdf.cell(0, 6, v, align="C", new_x="LMARGIN", new_y="NEXT")

    # ═══════════ TABLE OF CONTENTS ═══════════
    pdf.add_page()
    pdf.colored_header("Table of Contents")
    pdf.set_font("Helvetica", "", 10)
    for item in [
        "1.  Problem Statement & Motivation",
        "2.  RL Core Concepts",
        "3.  Theoretical Foundation: MDP & Course Alignment",
        "4.  Data Overview",
        "5.  RL Environment Design (ContactCenterEnv)",
        "6.  DQN Architecture & SB3 Settings",
        "7.  Training: 3-Phase Curriculum",
        "8.  Results & Evaluation (Sim)",
        "9.  Episode Deep Dive",
        "10. Visual Simulation Demo",
        "11. Real Data Evaluation (50K)",
        "12. Confusion Matrix & Routing Accuracy",
        "13. Bot-Biased DQN: Reward Shaping",
        "14. Episode Diagnostics: Rewards & Penalties",
        "15. Hyperparameter Optimization (Optuna)",
        "16. 3-Model Comparison",
        "17. Model Persistence - Save & Load",
        "18. Multi-Run Statistical Evaluation",
        "19. Optuna HPO + Bot-Biased Reward (4-Model)",
        "20. Production Deployment Architecture",
        "21. Conclusions & Business Recommendations",
    ]:
        pdf.cell(0, 7, f"    {item}", new_x="LMARGIN", new_y="NEXT")

    # ═══════════ 1. PROBLEM STATEMENT ═══════════
    pdf.add_page()
    pdf.colored_header("1. Problem Statement & Motivation")
    pdf.body(
        "Swiss POST's contact center handles ~1.7 million customer conversations per year across "
        "chatbots and human agents. During peak hours, queues build up, wait times spike, and "
        "escalation cascades through the system.\n\n"
        "The core question: can a Reinforcement Learning agent learn when to route calls to "
        "chatbots vs. human agents to minimize wait times while keeping costs low?"
    )
    pdf.sub_title("Why Reinforcement Learning?")
    pdf.table(["Approach", "Strength", "Limitation"],
        [["Rule-based", "Simple, interpretable", "Can't adapt to unseen patterns"],
         ["LSTM Forecasting", "Predicts future load", "Descriptive, not prescriptive"],
         ["Reinforcement Learning", "Learns optimal actions", "Needs careful env design"]],
        [45, 60, 61])

    # ═══════════ 2. RL CORE CONCEPTS ═══════════
    pdf.add_page()
    pdf.colored_header("2. RL Core Concepts")
    pdf.body("Before building the environment, we define the five building blocks of RL.")
    pdf.sub_title("State - What the Agent Sees (7 dimensions)")
    pdf.table(["#", "Feature", "Example", "What It Tells the Agent"],
        [["1","Queue length","0.60","How many cases waiting?"],
         ["2","Avg wait time","0.40","How long are customers waiting?"],
         ["3","Active agents","0.50","How much human capacity?"],
         ["4","Bot capacity","0.65","How much bot capacity?"],
         ["5","Escalation rate","0.15","Are bots failing?"],
         ["6","Hour of day","0.52 (=noon)","Peak hour coming?"],
         ["7","Demand","0.80","How many new cases arriving?"]],
        [10, 35, 30, 91])
    pdf.sub_title("Actions - What the Agent Does (5 choices)")
    pdf.table(["Action","ID","Effect","Cost"],
        [["Do Nothing","0","No intervention","Free"],
         ["Route Bot","1","Bot capacity +10%","0.5"],
         ["Route L1","2","Bot capacity -10%","2.0"],
         ["Escalate L2","3","30% to agents","3.0"],
         ["Add Agent","4","+1 human agent","5.0"]],
        [35,15,60,56])
    pdf.body("Key insight: The reward function is the steering wheel of RL.")

    # ═══════════ 3. THEORETICAL FOUNDATION ═══════════
    pdf.add_page()
    pdf.colored_header("3. Theoretical Foundation: MDP & Course Alignment")
    pdf.sub_title("Markov Decision Process (MDP) Formulation")
    pdf.table(["MDP Component","Symbol","Our Implementation"],
        [["State space","S","[queue, wait, agents, bot_cap, esc_rate, hour, demand]"],
         ["Action space","A","{0:nothing, 1:bot, 2:L1, 3:escalate, 4:add_agent}"],
         ["Transition","P(s'|s,a)","Deterministic: actions affect queue/capacity"],
         ["Reward","R(s,a)","Multi-factor: delay + throughput - cost"],
         ["Discount","gamma=0.99","Horizon ~100 steps (~4 days)"]],
        [35,30,101])
    pdf.sub_title("Algorithm Selection -- Course Connection")
    pdf.table(["Algorithm","Lecture","Category","Key Idea"],
        [["DQN","L10","Value-based","Q*(s,a) with neural net + replay buffer"],
         ["PPO","L13","Policy Grad.","Clipped surrogate (future work)"],
         ["MaskablePPO","L13 ext.","Constrained","PPO + action masking (future)"]],
        [35,20,30,81])
    pdf.sub_title("Why DQN and Not PPO/A2C?")
    pdf.table(["Factor","DQN (our choice)","PPO/A2C"],
        [["Action space","Designed for discrete","Works but overhead"],
         ["Sample efficiency","High (replay buffer)","Lower (on-policy)"],
         ["Sorting Center","DQN: 1,819 reward","PPO: -6.5M (collapsed)"],
         ["Stability","Target net + replay","Requires careful tuning"]],
        [40,63,63])

    # ═══════════ 4. DATA OVERVIEW ═══════════
    pdf.add_page()
    pdf.colored_header("4. Data Overview")
    pdf.table(["Property","Value"],
        [["File","student-chatbot_data.csv"],["Size","~535 MB"],
         ["Rows","1,698,894 conversations"],["Columns","26 features"],
         ["Date Range","May 2021 - Nov 2022"],["Languages","German, French, Italian"]],
        [50,116])
    pdf.sub_title("Interaction Types (RL Target Variable)")
    pdf.table(["Type","Count","%","Meaning"],
        [["Bot_Only","1,022,935","66.0%","Chatbot fully resolved"],
         ["Bot_to_Agent","515,804","33.3%","Bot failed, escalated to human"],
         ["Agent_Only","3,587","0.2%","Direct to human agent"]],
        [35,35,20,76])
    pdf.ln(2)
    pdf.sub_title("Operational Dashboard")
    pdf.add_image_safe(images, "fig_eda_dashboard")
    pdf.add_page()
    pdf.sub_title("Time Metrics -- RL Optimization Targets")
    pdf.add_image_safe(images, "fig_time_metrics")
    pdf.sub_title("Demand Patterns for RL Scheduling")
    pdf.add_image_safe(images, "fig_heatmaps")
    if "fig_bot_resolution" in images:
        pdf.add_page()
        pdf.sub_title("Bot Resolution Rate Over Time")
        pdf.add_image_safe(images, "fig_bot_resolution")

    # ═══════════ 5. ENVIRONMENT DESIGN ═══════════
    pdf.add_page()
    pdf.colored_header("5. RL Environment Design")
    pdf.body("We built custom Gymnasium environments for training and evaluation:")
    pdf.table(["Environment","Purpose","Key Difference"],
        [["ContactCenterEnv","Original training","Balanced reward function"],
         ["ContactCenterEnvBotBiased","Bot-biased training","5x bot bonus, 3x agent cost"],
         ["ContactCenterSim","Visual simulation","48h side-by-side demo"]],
        [55,45,66])
    pdf.sub_title("Reward Function Comparison")
    pdf.body("The reward function is the most critical design element.")
    pdf.table(["Component","Original DQN","Bot-Biased DQN","Change"],
        [["Bot resolve bonus","+0.3/resolve","+1.5/resolve","5x stronger"],
         ["Route-to-bot bonus","None","+3.0 (action=1)","NEW"],
         ["Agent staffing","-0.5/agent","-1.5/agent","3x more"],
         ["Excess agent","-1.5/extra","-3.0/extra","2x stronger"],
         ["Inaction bonus","+4.0","+1.0","4x weaker"],
         ["Bot route cost","0.5","0.2","Cheaper"]],
        [42,40,42,42])

    # ═══════════ 6. DQN ARCHITECTURE ═══════════
    pdf.add_page()
    pdf.colored_header("6. DQN Architecture & SB3 Settings")
    pdf.body("Architecture: Input(7) -> Hidden1(64/128, ReLU) -> Hidden2(64/128, ReLU) -> Output(5)")
    pdf.table(["SB3 Setting","Value","Purpose"],
        [["Policy","MlpPolicy","Feed-forward network"],
         ["Replay buffer","50,000 (uniform)","Experience replay (Lecture 10)"],
         ["Exploration","Linear eps-decay","1.0 -> eps_final"],
         ["Target network","Hard copy/250 steps","Stability"],
         ["Gradient clip","10.0","Prevents gradient explosion"],
         ["Framework","PyTorch","GPU if available"]],
        [42,55,69])
    pdf.sub_title("Agent Hyperparameter Summary")
    cw = [8,28,24,14,16,14,13,12,16,21]
    pdf.table(
        ["#","Agent","Algorithm","Type","LR","Disc.","Eps","Expl.F","Net","Training"],
        [["1","Random","Uniform","Base","--","--","--","--","--","None"],
         ["2","Always Bot","Fixed","Base","--","--","--","--","--","None"],
         ["3","Always Agent","Fixed","Base","--","--","--","--","--","None"],
         ["4","Do Nothing","Fixed","Base","--","--","--","--","--","None"],
         ["5","Heuristic","Rule-Based","Base","--","--","--","--","--","Hand-coded"],
         ["6","Original DQN","DQN (SB3)","RL","5e-4","0.99","0.05","0.40","[64,64]","150K"],
         ["7","Bot-Biased","DQN (SB3)","RL","5e-4","0.99","0.05","0.40","[64,64]","150K"],
         ["8","Optuna DQN","DQN (SB3)","RL","2.5e-4","0.993","0.10","0.43","[128,128]","150K"],
         ["9","Optuna+BB","DQN (SB3)","RL","2.0e-4","0.999","0.01","0.33","[256,128]","150K"]],
        cw)

    # ═══════════ 7. TRAINING ═══════════
    pdf.colored_header("7. Training: 3-Phase Curriculum")
    pdf.body("Curriculum learning prevents early collapse in high-demand environments.")
    pdf.table(["Phase","Difficulty","Steps","Demand","Purpose"],
        [["1. Easy","0.3","50,000","30%","Learn basic actions"],
         ["2. Medium","0.6","50,000","60%","Queue management"],
         ["3. Hard","1.0","50,000","Full","Peak hour mastery"],
         ["Total","--","150,000","--","~750 episodes"]],
        [28,28,28,35,47])

    # ═══════════ 8-18 (same as v1.8) ═══════════
    pdf.add_page()
    pdf.colored_header("8. Results & Evaluation (Simulation)")
    pdf.add_image_safe(images, "fig_policy_comparison")
    pdf.body("Key finding: DQN learns strategic inaction -- 'Do Nothing' is the dominant action (72.8%).")

    pdf.add_page()
    pdf.colored_header("9. Episode Deep Dive")
    pdf.add_image_safe(images, "fig_episode_trace")

    pdf.add_page()
    pdf.colored_header("10. Visual Simulation Demo")
    pdf.body("48-hour ContactCenterSim: (1) No Intervention vs (2) RL Agent.")
    pdf.add_image_safe(images, "fig_simulation")
    pdf.add_page()
    pdf.sub_title("Zoomed Critical Window")
    pdf.add_image_safe(images, "fig_critical_window")
    pdf.sub_title("Contact Center Schematic")
    pdf.add_image_safe(images, "fig_schematic")
    pdf.add_page()
    pdf.sub_title("Impact Summary -- KPI Dashboard")
    pdf.add_image_safe(images, "fig_impact_dashboard")

    pdf.add_page()
    pdf.colored_header("11. Real Data Evaluation (50K Sample)")
    pdf.body("50,000 real Swiss POST conversations evaluated against the trained DQN.")
    pdf.add_image_safe(images, "fig_eval_profile")

    pdf.add_page()
    pdf.colored_header("12. Confusion Matrix & Routing Accuracy")
    pdf.table(["Metric","Value"],
        [["Accuracy","52.3%"],["Precision","61.9%"],["Recall","73.5%"],
         ["F1 Score","0.672"],["Dominant Action","Do Nothing (72.8%)"]],
        [83,83])
    pdf.add_image_safe(images, "fig_routing_eval")
    if "fig_caller_criteria" in images:
        pdf.add_page()
        pdf.sub_title("Deep Dive -- Caller Criteria Analysis")
        pdf.add_image_safe(images, "fig_caller_criteria")
    if "fig_caller_criteria2" in images:
        pdf.add_image_safe(images, "fig_caller_criteria2")

    pdf.add_page()
    pdf.colored_header("13. Bot-Biased DQN: Impact of Reward Shaping")
    pdf.body("Same hyperparameters, different reward weights. Bot routing jumps from 6% to 85%.")
    pdf.table(["Metric","Original DQN","Bot-Biased DQN","Change"],
        [["Accuracy","52.3%","66.4%","+14.1pp"],
         ["Recall","73.5%","99.6%","+26.1pp"],
         ["F1 Score","0.672","0.797","+12.5pp"],
         ["Bot Routing","6.1%","85.2%","+1,288%"]],
        [38,40,44,44])
    pdf.add_image_safe(images, "fig_reward_shaping")

    pdf.add_page()
    pdf.colored_header("14. Episode Diagnostics: Rewards & Penalties")
    pdf.add_image_safe(images, "fig_episode_diagnostics")

    pdf.add_page()
    pdf.colored_header("15. Hyperparameter Optimization with Optuna")
    pdf.body("Optuna TPE sampler, 15 trials, 3-phase curriculum per trial.")
    pdf.table(["Hyperparameter","Hand-Tuned","Optuna Best (#13)"],
        [["Learning Rate","5.00e-04","2.53e-04"],
         ["Discount (gamma)","0.9900","0.9927"],
         ["Epsilon Final","0.050","0.103"],
         ["Expl. Fraction","0.400","0.426"],
         ["Network Arch.","[64, 64]","[128, 128]"]],
        [55,55,56])
    pdf.add_image_safe(images, "fig_optuna")

    pdf.add_page()
    pdf.colored_header("16. 3-Model Comparison Dashboard")
    pdf.body("All three DQN variants evaluated on 20 episodes each.")
    pdf.table(["Metric","Original","Bot-Biased","Optuna","Winner"],
        [["Avg Wait","13.4 min","9.8 min","21.4 min","Bot-Biased"],
         ["Throughput","0.99","1.00","0.99","Bot-Biased"],
         ["Bot Resolved","1,851","2,236","1,993","Bot-Biased"],
         ["Total Cost","457","400","341","Optuna"]],
        [35,32,32,32,35])
    pdf.add_image_safe(images, "fig_3model_comparison")

    pdf.add_page()
    pdf.colored_header("17. Model Persistence -- Save & Load")
    pdf.table(["Model","File","Size","Key Feature"],
        [["Original DQN","dqn_original.zip","100 KB","Conservative routing"],
         ["Bot-Biased DQN","dqn_bot_biased.zip","100 KB","85% bot routing"],
         ["Optuna DQN","dqn_optuna.zip","306 KB","Lowest cost"],
         ["Optuna+BotBiased","dqn_bb_optuna.zip","578 KB","Optimized bot-biased"]],
        [38,42,25,61])

    pdf.colored_header("18. Multi-Run Statistical Evaluation")
    pdf.body("5 runs x 20 episodes each with different random seeds. High variance expected "
             "due to stochastic Poisson demand. Relative model ranking consistent across runs.")

    # ═══════════ 19. OPTUNA + BOT-BIASED (NEW) ═══════════
    pdf.add_page()
    pdf.colored_header("19. Optuna HPO + Bot-Biased Reward (4-Model)")
    pdf.body(
        "Can we combine the Bot-Biased reward function (best quality: F1=0.797, wait=9.8 min) "
        "with Optuna hyperparameter optimization (lowest cost: 341)? We ran 15 Optuna trials "
        "using the Bot-Biased environment, then trained the best configuration for 150K steps."
    )
    pdf.sub_title("Optuna-Tuned vs Hand-Tuned Hyperparameters (Bot-Biased Env)")
    pdf.table(["Hyperparameter","Hand-Tuned","Optuna Best"],
        [["Learning Rate","5.00e-04","2.00e-04"],
         ["Buffer Size","50,000","10,000"],
         ["Batch Size","64","256"],
         ["Target Update","250","250"],
         ["Expl. Fraction","0.40","0.33"],
         ["Epsilon Final","0.050","0.010"],
         ["Discount (gamma)","0.9900","0.9989"],
         ["Network Arch.","[64, 64]","[256, 128]"]],
        [50,55,61])

    pdf.sub_title("4-Model Comparison (20 episodes each)")
    pdf.table(["Metric","Original","Bot-Biased","Optuna","Optuna+BB","Winner"],
        [["Avg Wait","22.7 min","9.8 min","12.7 min","9.8 min","Bot-Biased / O+BB"],
         ["Throughput","0.98","0.99","0.99","1.00","Optuna+BB"],
         ["Bot Resolved","1,622","2,236","2,103","2,236","Bot-Biased / O+BB"],
         ["Total Cost","310","400","368","412","Original"]],
        [28,28,28,28,28,26])

    pdf.body(
        "Key finding: Optuna+BotBiased matched Bot-Biased on quality (wait=9.8 min, "
        "bot_resolved=2,236) with slightly better throughput (1.00), but cost increased to 412 "
        "(vs 400). The hand-tuned Bot-Biased DQN was already near-optimal for this reward function. "
        "Conclusion: Bot-Biased DQN remains the recommended model for balancing quality and cost."
    )
    pdf.add_image_safe(images, "fig_4model_comparison")

    # ═══════════ 20. PRODUCTION DEPLOYMENT (NEW) ═══════════
    pdf.add_page()
    pdf.colored_header("20. Production Deployment Architecture")
    pdf.body(
        "How would this RL model work in a real Swiss POST contact center? This section presents "
        "the end-to-end architecture for deploying the trained DQN agent as a live routing "
        "decision engine, fed by real-time call center data streams."
    )
    pdf.sub_title("6-Component Deployment Pipeline")
    pdf.table(["#","Component","Technology","Purpose"],
        [["1","Feature Pipeline","Kafka / Redis","Events -> 7-dim observation"],
         ["2","RL Inference","FastAPI + SB3","model.predict(obs) -> action"],
         ["3","Action Executor","ACD API","Send routing command"],
         ["4","Reward Calculator","Async worker","Compute reward after call"],
         ["5","Replay Buffer","PostgreSQL","Store (s,a,r,s') tuples"],
         ["6","Model Registry","MLflow / W&B","Version control + A/B test"]],
        [10,38,38,80])

    pdf.sub_title("State Vector Mapping to Real Systems")
    pdf.table(["Observation","Real Data Source","Protocol"],
        [["hour_norm","System clock","Trivial"],
         ["queue_length","ACD (Genesys, Five9)","REST / WebSocket"],
         ["avg_wait","ACD real-time stats","REST"],
         ["bot_resolved_ratio","Chatbot platform","Webhook"],
         ["agent_utilization","WFM (NICE, Verint)","REST"],
         ["language_complexity","NLP classifier","Real-time model"],
         ["day_type","Calendar API","Trivial"]],
        [42,50,74])

    pdf.sub_title("Safe Rollout Strategy")
    pdf.table(["Phase","Duration","Traffic","What Happens"],
        [["Shadow Mode","2-4 weeks","0% (log only)","RL suggests, humans decide"],
         ["Canary","2 weeks","10%","RL decides, monitor KPIs"],
         ["Gradual Rollout","4 weeks","10->50->100%","Increase if KPIs hold"],
         ["Online Learning","Ongoing","100%","Nightly fine-tune from buffer"]],
        [35,28,30,73])

    pdf.sub_title("Production Architecture Diagram")
    pdf.add_image_safe(images, "fig_prod_architecture")

    pdf.body(
        "The FastAPI inference service wraps the trained DQN model behind a REST endpoint. "
        "Each call center event is transformed into a 7-dim observation vector, the model predicts "
        "an action in <1ms, and the routing command is sent to the ACD. After each interaction "
        "completes, the reward calculator stores transition tuples for nightly retraining."
    )

    # ═══════════ 21. CONCLUSIONS ═══════════
    pdf.add_page()
    pdf.colored_header("21. Conclusions & Business Recommendations")
    pdf.bold_body("Can RL Route Calls Correctly? YES.")
    pdf.sub_title("What the Agent Learned")
    pdf.table(["Learned Behavior","Business Impact"],
        [["Route to bot at low demand","Reduces agent cost"],
         ["Add agents before peaks","Prevents queue overflow"],
         ["Minimize escalations","Keeps resolution rate high"],
         ["Strategic inaction (73%)","Cost-efficient operation"]],
        [83,83])
    pdf.sub_title("Key RL Insights")
    for insight in [
        "1. Reward shaping is the steering wheel -- same HP, different rewards = 6% to 85% bot routing",
        "2. Curriculum learning prevents early collapse in high-demand environments",
        "3. Strategic inaction (Do Nothing 73%) is cost-efficient, not lazy",
        "4. Multi-objective tradeoff: no single model wins all metrics (Pareto front)",
        "5. Real-data validation catches distribution shift that simulation misses",
        "6. Optuna HPO confirms hand-tuned Bot-Biased DQN was already near-optimal",
    ]:
        pdf.body(insight)

    pdf.sub_title("Complete Course Alignment")
    pdf.table(["Course Topic","Our Implementation"],
        [["L2: MDP Formulation","7-dim state, 5 actions, multi-factor reward"],
         ["L5: Q-Learning / TD","DQN builds on Q-learning with neural net"],
         ["L10: DQN (CartPole)","SB3 DQN: replay, target net, eps-greedy"],
         ["L11-13: Policy Gradient","Discussed why PPO/A2C less suitable"],
         ["HP tuning","Optuna Bayesian (15 trials, TPE)"],
         ["Curriculum learning","3-phase: Easy -> Medium -> Hard"],
         ["Reward shaping","5x bot bonus, 3x agent cost -> new policy"],
         ["Evaluation","50K real data, confusion matrices"],
         ["Model persistence","Save/load all agents"],
         ["Production deployment","FastAPI + rollout strategy (v1.9 new)"],
         ["Sister project","Validated across Sorting Center domain"]],
        [50,116])

    pdf.sub_title("Connection to Sorting Center Project")
    pdf.table(["Aspect","Sorting Center","Chatbot"],
        [["Domain","Package sorting","Call routing"],
         ["Best algo","DQN scratch (1,819)","DQN SB3 (F1=0.797)"],
         ["Actions","Add/remove chutes","Route bot/agent"],
         ["Key insight","Action masking","Reward shaping"],
         ["Shared","Strategic inaction","Strategic inaction"],
         ["Curriculum","3-phase","3-phase"]],
        [35,65,66])

    pdf.sub_title("Future Work")
    pdf.table(["Limitation","Extension"],
        [["DQN only","Add PPO, A2C, MaskablePPO"],
         ["No action masking","MaskablePPO for invalid actions"],
         ["Simulated env","Connect to live POST data feed"],
         ["Fixed rewards","Multi-objective optimization (Pareto)"],
         ["No RLHF","Use FP to train chatbot quality"]],
        [55,111])

    pdf.ln(10)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(56, 132, 187)
    pdf.cell(0, 8, "Final Takeaway", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5,
        "v1.9 is a complete RL pipeline: (1) theoretically grounded with MDP formulation, "
        "(2) fully course-aligned covering Lectures 2, 5, 10, 11-13, "
        "(3) data-driven using 1.7M real Swiss POST conversations, "
        "(4) comprehensive with 4 trained DQN agents + baselines, "
        "(5) scientifically rigorous with multi-run evaluation and real-data validation, "
        "(6) interpretable with simulation demos and confusion matrices, "
        "(7) business-ready with cost-benefit analysis and deployment-ready saved models, and "
        "(8) production-architected with FastAPI service, rollout strategy, and feedback loop. "
        "All work consolidated in a single 78-cell notebook for reproducibility."
    )

    return pdf


def main():
    tmp_dir = tempfile.mkdtemp(prefix="chatbot_pdf_")
    try:
        print("Extracting images from notebook...")
        images = extract_images(NOTEBOOK, tmp_dir)
        print(f"  Found {len(images)} plot images: {list(images.keys())}")

        print("Building PDF report v1.9...")
        pdf = build_report(images)
        pdf.output(str(OUT_PDF))
        size_kb = OUT_PDF.stat().st_size / 1024
        print(f"\nPDF generated: {OUT_PDF}")
        print(f"Size: {size_kb:.0f} KB")
        print(f"Pages: ~{pdf.page_no()}")
        print(f"Images embedded: {len(images)}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
