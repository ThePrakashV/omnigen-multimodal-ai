import { compactJson } from "./neurosymCsv";
import type { DirectMode, NeuroMode } from "./neurosymTypes";

export const MAX_QUESTION = 2000;
export const SAMPLE_QUESTION =
  "Ice cream sales and drowning both go up in summer. Heat affects both of them. Does ice cream cause drowning?";

export const TABS: { mode: NeuroMode; label: string }[] = [
  { mode: "ask", label: "Ask" },
  { mode: "causal", label: "Causal graph" },
  { mode: "compare", label: "See vs Do" },
  { mode: "query", label: "Bayes query" },
  { mode: "discover", label: "Discovery" },
  { mode: "hypotheses", label: "Hypotheses" },
  { mode: "generate", label: "Generate" },
  { mode: "belief", label: "Belief" },
  { mode: "utility", label: "Utility" },
  { mode: "interval", label: "Interval" },
  { mode: "rules_conf", label: "Rule confidence" },
  { mode: "prob_decide", label: "Prob. decide" },
];

export const HINTS: Record<NeuroMode, string> = {
  ask: "Question-ah English-la ezhudhu. Model adhai oru structured problem-ah maathum, appuram engine solve pannum. Model kudukkura numbers assumption mattum, data illa. Small model, 1-2 nimisham aagalam.",
  causal:
    "Arrows (cause -> effect), treatment, outcome. Confounders, mediators, adjust panna vendiya variables varum. Idhu un graph-oda assumption mela dhaan nikkum, proof illa.",
  compare:
    "Bayesian network. 'See' = X value-ah paakkurom, 'Do' = X-ah naama set pannurom. Rendukkum gap irundha, association = causation illa (confounding).",
  query:
    "Bayesian network-la exact probability. evidence = paartha values, do = set panna values.",
  discover:
    "Numeric columns kudu (JSON allathu CSV paste). Candidate relationships varum, proof illa. Undirected line = direction theriyadhu.",
  hypotheses:
    "Un cause -> effect hypotheses-ah data-vum graph-um vachu test pannum. Evidence level + confidence kaattum.",
  generate:
    "Model hypotheses suggest pannum, engines test pannum. Model guess mattum, adhu evidence level-ah uyarthadhu. Slow aagalam.",
  belief:
    "Prior belief + evidence (likelihood ratio, allathu sensitivity + specificity). Posterior varum.",
  utility: "Options, outcomes (probability + utility). Expected utility-la rank pannum.",
  interval:
    "'values' irundha bootstrap interval (mean/median). 'successes' + 'trials' irundha rate-ku credible interval.",
  rules_conf:
    "Phase 20 rules + ovvoru rule/fact-ku confidence (0 mudhal 1). Derived facts-ku confidence varum.",
  prob_decide:
    "Phase 20 decision engine, aana outcomes-ku probability undu. Winner evlo stable-nu simulation-la kaattum.",
};

// Small deterministic data set (no real data): heat drives both ice cream and drowning.
function exampleColumns(): Record<string, number[]> {
  let state = 12345;
  function uniform(): number {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  function normal(): number {
    const u = Math.max(uniform(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * uniform());
  }
  const round = (x: number) => Math.round(x * 100) / 100;
  const heat: number[] = [];
  const iceCream: number[] = [];
  const drowning: number[] = [];
  for (let i = 0; i < 150; i += 1) {
    const h = normal();
    heat.push(round(h));
    iceCream.push(round(h + 0.7 * normal()));
    drowning.push(round(h + 0.7 * normal()));
  }
  return { heat, ice_cream: iceCream, drowning };
}

export const EXAMPLE_COLUMNS = exampleColumns();

const GRAPH_EDGES = [
  { cause: "heat", effect: "ice_cream" },
  { cause: "heat", effect: "drowning" },
];

const NETWORK = [
  { name: "heat", states: ["hot", "cool"], parents: [], cpt: [{ given: [], probs: [0.4, 0.6] }] },
  {
    name: "ice_cream",
    states: ["high", "low"],
    parents: ["heat"],
    cpt: [
      { given: ["hot"], probs: [0.8, 0.2] },
      { given: ["cool"], probs: [0.2, 0.8] },
    ],
  },
  {
    name: "drowning",
    states: ["yes", "no"],
    parents: ["heat"],
    cpt: [
      { given: ["hot"], probs: [0.3, 0.7] },
      { given: ["cool"], probs: [0.05, 0.95] },
    ],
  },
];

export const EXAMPLES: Record<DirectMode, string> = {
  causal: compactJson({
    edges: [...GRAPH_EDGES, { cause: "ice_cream", effect: "drowning" }],
    treatment: "ice_cream",
    outcome: "drowning",
    independence: [{ x: "ice_cream", y: "drowning", given: ["heat"] }],
  }),
  compare: compactJson({
    nodes: NETWORK,
    target: "drowning",
    treatment: "ice_cream",
    state: "high",
  }),
  query: compactJson({
    nodes: NETWORK,
    target: "drowning",
    evidence: { ice_cream: "high" },
    do: {},
  }),
  discover: compactJson({ columns: EXAMPLE_COLUMNS, alpha: 0.01, max_conditioning: 2 }),
  hypotheses: compactJson({
    hypotheses: [
      { cause: "ice_cream", effect: "drowning", mechanism: "people who eat ice cream swim more" },
      { cause: "heat", effect: "drowning", mechanism: "hot days bring more swimmers" },
    ],
    columns: EXAMPLE_COLUMNS,
    edges: GRAPH_EDGES,
    alpha: 0.05,
  }),
  generate: compactJson({
    variables: ["heat", "ice_cream", "drowning"],
    context: "Daily numbers from a beach town in summer.",
    max_hypotheses: 4,
    columns: EXAMPLE_COLUMNS,
    edges: GRAPH_EDGES,
    alpha: 0.05,
  }),
  belief: compactJson({
    prior: 0.1,
    items: [
      { name: "positive_test", sensitivity: 0.9, specificity: 0.8, positive: true },
      { name: "has_symptoms", likelihood_ratio: 2 },
    ],
  }),
  utility: compactJson({
    options: {
      safe: [{ probability: 1, utility: 5 }],
      risky: [
        { probability: 0.5, utility: 20 },
        { probability: 0.5, utility: -4 },
      ],
    },
  }),
  interval: compactJson({
    values: [4.1, 5.2, 4.8, 6.0, 5.5, 4.9, 5.1, 5.7, 4.6, 5.3],
    statistic: "mean",
    level: 0.95,
    n_boot: 1000,
    seed: 0,
  }),
  rules_conf: compactJson({
    rules: [
      { name: "r1", if_all: ["has_fever", "has_cough"], then: "maybe_flu", confidence: 0.8 },
      { name: "r2", if_all: ["maybe_flu"], then: "needs_rest", confidence: 0.9 },
      { name: "r3", if_all: ["has_cough"], then: "maybe_flu", confidence: 0.3 },
    ],
    facts: [
      { fact: "has_fever", confidence: 1 },
      { fact: "has_cough", confidence: 0.5 },
    ],
  }),
  prob_decide: compactJson({
    options: {
      Plan_A: {
        profit: [
          { probability: 0.5, value: 100 },
          { probability: 0.5, value: 60 },
        ],
        risk: [{ probability: 1, value: 4 }],
      },
      Plan_B: {
        profit: [{ probability: 1, value: 70 }],
        risk: [{ probability: 1, value: 2 }],
      },
    },
    criteria: [
      { name: "profit", weight: 2, higher_is_better: true },
      { name: "risk", weight: 1, higher_is_better: false },
    ],
    draws: 300,
    seed: 0,
  }),
};

// Modes whose JSON body has a "columns" field (CSV helper is shown for these).
export const COLUMN_MODES: DirectMode[] = ["discover", "hypotheses", "generate"];