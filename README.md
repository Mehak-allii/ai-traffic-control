# AI Adaptive Traffic Signal Control (AI2002 – Path A)

A deep reinforcement-learning agent controls the traffic signal at six junction layouts simulated in SUMO.
Traffic includes cars, motorbikes, trucks, buses, vans, ambulances and pedestrians.

| Layout | Type | Source |
|---|---|---|
| `city4way` | 4-way crossroads, two lanes each way | built with netconvert |
| `tjunction` | 3-way T-junction (main road + side street) | built with netconvert |
| `oneway` | one-way street (3 lanes) crossing a two-way road | built with netconvert |
| `midblock` | two-way road with a signalised pedestrian crossing | built with netconvert |
| `cologne1` | real junction in Cologne | RESCO benchmark + sidewalks/crossings |
| `ingolstadt1` | real junction in Ingolstadt | RESCO benchmark + sidewalks/crossings |

## The AI

**Dueling Double DQN with 3-step returns, learning from demonstrations (DQfD-style).** One agent is trained per junction.

1. **Demonstrations:** the agent watches 8 simulated days controlled by Max-Pressure, the strongest rule-based controller.
2. **Imitation:** 6,000 gradient steps (TD loss + large-margin loss) teach it to copy Max-Pressure.
3. **Reinforcement learning:** it then controls the signal itself for 70–90 days (low, normal, rush-hour and surge traffic, extra ambulances) and learns to improve on its teacher.

Every 10 episodes the policy is scored on validation days 11–13. The best checkpoint is kept, and the imitation-only checkpoint is one of the candidates. Test days 16–25 are only used for the final benchmark.

Every 5 s the agent decides whether to **keep** the current green or **switch**. On a switch, the phase with the most waiting vehicles and pedestrians goes next.

## Signal Guard (applies to every controller)

* Yellow 3 s, then all-red held until the junction box **and the crossings** are empty (2–8 s, up to 12 s while people finish crossing).
* Min / max green 10 s / 60 s.
* **Walk signals:** a crossing is green only when no traffic enters from, or drives straight into, the road it crosses. Turning vehicles must give way to pedestrians.
* **Ambulance priority:** an ambulance within 200 m gets a green, preferably a protected one (capped at 60 s per ambulance).
* **Vehicle fairness:** if the front car of any lane has waited 90 s, its movement is served next.
* **Pedestrian fairness:** nobody waits at the kerb longer than about 60 s.
* **Queue-clearing green:** a new green is held long enough to drain the waiting queue (about 2 s per car, max 45 s).
* **Unblock arrow:** a lane whose front car hasn't moved on green for 12 s (a left-turner waiting for a gap) gets a protected arrow.
* **250 m detection zone** per road, reaching across road-segment joins.

## Setup (Windows / VS Code)

Use **Python 3.12** if `torch` fails to install on 3.14.

```bash
cd traffic_ai
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The trained models, results and datasets are included, so the app works right away.

## Reproduce everything (optional)

```bash
python -m scenarios.build_scenarios                    # build the 4 layouts, add crossings to RESCO junctions
python -m training.train_dqn --scenario city4way       # ~20-40 min per junction on a laptop CPU
python -m training.evaluate --scenario city4way        # benchmark on unseen test days
python -m prediction.build_dataset --scenario city4way # step logs + regression dataset
python -m prediction.train_regressors --scenario city4way
```

## Project structure

```
config.py                 all tunable values (timings, reward, DQN hyper-parameters, scenarios)
scenarios/build_scenarios.py  builds the junction networks and demand
env/demand.py             mixed traffic: demand levels, surge, vehicle types, ambulances, pedestrians
env/traffic_env.py        TraCI environment: state, Signal Guard, walk signals, reward, metrics, logs
env/geometry.py           map data for the animation (roads, sidewalks, crossings, buildings, trees)
controllers/              Fixed-Time, Max-Pressure, Longest-Queue, DQN agent
training/                 DQN training + benchmark evaluation
prediction/               step logs, regression dataset, Linear Regression / Random Forest / Gradient Boosting
search_opt/               BFS, DFS, Greedy First Search, A*, CSP, hill climbing, genetic algorithm
app.py, app/              Streamlit dashboard and the animated day-time junction view
```

## Tests and deployment

```
python -m pytest tests -q          # 102 automated tests (prediction, DQN, classic AI, SUMO safety)
python -m tests.make_evidence      # writes testing evidence to results/
```
Deployment on Streamlit Community Cloud: see `DEPLOY.md`.
