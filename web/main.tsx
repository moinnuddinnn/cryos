import { AnimatePresence, MotionConfig, motion } from "motion/react";
import Lenis from "lenis";
import "lenis/dist/lenis.css";
import { Halftone } from "./Halftone";
import { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

type Evidence = {
  system_in_training: boolean;
  composition_in_training: boolean;
  training_count: number;
  archive_count: number;
  measurements_kelvin: number[];
  mean_kelvin: number | null;
  range_kelvin: [number, number] | null;
  absolute_mean_gap_kelvin: number | null;
  mae_kelvin: number | null;
};

function TrainingPanel({ data }: { data: Evidence }) {
  const status = data.composition_in_training
    ? "Seen in training"
    : data.system_in_training
      ? "New ratio · familiar element set"
      : "Unseen element set";
  const kelvin = (v: number | null) => (v === null ? "—" : v.toFixed(2) + " K");
  return (
    <motion.article
      layout="position"
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="evidence"
      aria-label="Training data"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3>Measurement comparison</h3>
        <strong>{status}</strong>
      </div>
      <dl>
        <div>
          <dt>Training rows</dt>
          <dd>{data.training_count}</dd>
        </div>
        <div>
          <dt>Archive rows</dt>
          <dd>{data.archive_count}</dd>
        </div>

        {data.range_kelvin && (
          <>
            <div>
              <dt>Measured mean</dt>
              <dd>{kelvin(data.mean_kelvin)}</dd>
            </div>
            <div>
              <dt>Measured range</dt>
              <dd>{data.range_kelvin.map((v) => v.toFixed(2)).join("–")} K</dd>
            </div>
            <div>
              <dt>Gap from mean</dt>
              <dd>{kelvin(data.absolute_mean_gap_kelvin)}</dd>
            </div>
            <div>
              <dt>Mean absolute error</dt>
              <dd>{kelvin(data.mae_kelvin)}</dd>
            </div>
          </>
        )}
      </dl>
      {data.archive_count > 0 && (
        <details>
          <summary>
            View {data.archive_count} recorded{" "}
            {data.archive_count === 1 ? "temperature" : "temperatures"}
          </summary>
          <p className="readings">
            {data.measurements_kelvin.map((t) => t + " K").join("   ·   ")}
          </p>
        </details>
      )}
      <p>
        {data.composition_in_training
          ? "These measurements were used for training."
          : data.archive_count
            ? "The archive contains this composition, but the model did not train on it."
            : "No measurements match these element ratios in the UCI archive."}
        {data.archive_count > 0 &&
          " MAE uses individual readings. Both errors use the unrounded prediction."}
      </p>
    </motion.article>
  );
}

type Result = {
  evidence: Evidence;
  composition: Record<string, number>;
  formula: string;
  tc_kelvin: number;
  interval_kelvin: number[];
  warnings: string[];
  outside_features: string[];
  system: string;
};
type DataSet = {
  elements: string[];
  histogram: number[];
  edges: number[];
  scores: Record<string, Record<string, number[]>>;
  study: {
    mean_absolute_shap: Record<string, number>;
    learning_curve: number[][];
  };
  rmse: number;
  coverage: number;
};
async function get<T>(url: string, formula?: string): Promise<T> {
  const response = await fetch(
    url,
    formula === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ formula }),
        },
  );
  const body = await response.json();
  if (!response.ok)
    throw Error(
      typeof body.detail === "string"
        ? body.detail
        : "Check your formula and try again.",
    );
  return body;
}
function save(data: unknown, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  a.download = name + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
const periods = [
  "H . . . . . . . . . . . . . . . . He",
  "Li Be . . . . . . . . . . B C N O F Ne",
  "Na Mg . . . . . . . . . . Al Si P S Cl Ar",
  "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr",
  "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe",
  "Cs Ba La Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn",
  ". . . Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu",
];
function Distribution({ data, result }: { data: DataSet; result?: Result }) {
  const [hover, inspect] = useState<number | null>(null);
  const peak = Math.max(...data.histogram);
  const x = (k: number) => k * 3;
  const focus = result?.tc_kelvin;
  const band = result?.interval_kelvin;
  return (
    <figure>
      <figcaption>
        <span>Archive distribution</span>
        <span>
          {hover === null
            ? "21,263 observations"
            : data.edges[hover] +
              "–" +
              data.edges[hover + 1] +
              " K · " +
              data.histogram[hover].toLocaleString("en-US") +
              " rows"}
        </span>
      </figcaption>
      <svg
        role="img"
        aria-label="Archive measurements in two kelvin bins, logarithmic count scale. Azure line marks the estimate."
        viewBox="-8 0 590 174"
        onMouseLeave={() => inspect(null)}
      >
        {[1, 10, 100, 1000].map((n) => (
          <line
            key={n}
            x1="0"
            x2="570"
            y1={143 - (112 * Math.log1p(n)) / Math.log1p(peak)}
            y2={143 - (112 * Math.log1p(n)) / Math.log1p(peak)}
            stroke="#282a29"
            strokeDasharray="2 4"
          />
        ))}
        {band && (
          <rect
            x={Math.max(0, x(band[0]))}
            width={Math.max(
              0,
              Math.min(570, x(band[1])) - Math.max(0, x(band[0])),
            )}
            y={19}
            height={124}
            fill="var(--ice)"
            opacity=".08"
          />
        )}
        {data.histogram.map((count, i) => {
          const h = (112 * Math.log1p(count)) / Math.log1p(peak);
          return (
            <g key={i} onMouseEnter={() => inspect(i)}>
              <rect
                x={i * 6}
                y={143 - h}
                width={4}
                height={h}
                fill={hover === i ? "white" : "#828984"}
              />
              <rect x={i * 6} width={6} height={143} fill="transparent" />
            </g>
          );
        })}
        {focus !== undefined && focus >= 0 && focus <= 190 && (
          <g pointerEvents="none" fill="var(--ice)">
            <path
              d={"M" + x(focus) + " 14v129"}
              stroke="currentColor"
              style={{ color: "var(--ice)" }}
              strokeWidth="2"
            />
            <circle cx={x(focus)} cy="14" r="4" />
          </g>
        )}
        {[0, 25, 50, 75, 100, 125, 150, 175].map((n) => (
          <text
            key={n}
            x={x(n)}
            y={164}
            textAnchor="middle"
            fontSize={12}
            fill="#bcbfbc"
          >
            {n}
          </text>
        ))}
        <text x="570" y="164" textAnchor="end" fontSize="12" fill="white">
          K
        </text>
      </svg>
      <div className="legend">
        <span>Rows per 2 K · log(1 + count)</span>
        {result && <span>Estimate &amp; 90% interval</span>}
      </div>
    </figure>
  );
}
function Lab({ data, initial }: { data: DataSet; initial: string }) {
  const [formula, set] = useState(initial),
    [result, show] = useState<Result>(),
    [error, fail] = useState(""),
    [busy, wait] = useState(false);
  function edit(s: string) {
    set(s);
    show(undefined);
    fail("");
  }
  async function run() {
    wait(true);
    fail("");
    show(undefined);
    try {
      show(await get<Result>("/predict", formula.trim()));
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  useEffect(() => {
    void run();
  }, []);
  return (
    <>
      <div className="heading">
        <small>01 / Prediction lab</small>
        <h1>Critical temperature</h1>
        <p>
          Estimate the superconducting transition temperature from a chemical
          formula.
        </p>
      </div>
      <div className="workbench">
        <article className="entry">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              run();
            }}
          >
            <label htmlFor="formula">Chemical formula</label>
            <div className="field">
              <input
                id="formula"
                maxLength={256}
                disabled={busy}
                value={formula}
                onChange={(e) => edit(e.target.value)}
                placeholder="MgB2"
              />
              <button className="primary" disabled={busy || !formula.trim()}>
                {busy ? "Calculating…" : "Predict  →"}
              </button>
            </div>
          </form>
          <div className="examples">
            {["MgB2", "YBa2Cu3O7", "HgBa2Ca2Cu3O8"].map((s) => (
              <button disabled={busy} key={s} onClick={() => edit(s)}>
                {s}
              </button>
            ))}
            <button disabled={busy} onClick={() => edit("")}>
              Clear
            </button>
          </div>
          {error && <p role="alert">{error}</p>}
          {result && (
            <div className="atoms">
              <div>Atomic fraction</div>
              {Object.entries(result.composition).map(([symbol, n]) => {
                const fraction =
                  (100 * n) /
                  Object.values(result.composition).reduce((a, b) => a + b, 0);
                return (
                  <div className="fraction" key={symbol}>
                    <b>{symbol}</b>
                    <div>
                      <div style={{ width: fraction + "%" }} />
                    </div>
                    <span>{fraction.toFixed(1)}%</span>
                  </div>
                );
              })}
            </div>
          )}
          <details className="mt-6">
            <summary>Build with the periodic table</summary>
            <p>
              Select an element to append its symbol. Type quantities in the
              formula field.
            </p>
            <div className="overflow-auto">
              <div className="period">
                {periods
                  .join(" ")
                  .split(" ")
                  .map((s, i) =>
                    s === "." ? (
                      <span key={i} />
                    ) : (
                      <button
                        key={i}
                        disabled={busy || !data.elements.includes(s)}
                        onClick={() => edit(formula + s)}
                      >
                        {s}
                      </button>
                    ),
                  )}
              </div>
            </div>
          </details>
        </article>
        <article className="output" aria-live="polite">
          <div className="split">
            <label>
              Predicted T<sub>c</sub>
            </label>
            {result && (
              <button
                className="text"
                onClick={() => save(result, "cryos-prediction")}
              >
                Export prediction ↓
              </button>
            )}
          </div>
          <motion.div layout="position" className="split reading">
            <motion.h2
              key={result?.formula ?? "empty"}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
            >
              {result ? result.tc_kelvin.toFixed(2) + " K" : "— K"}
            </motion.h2>
            {result && (
              <div>
                90% group interval
                <br />
                <strong>
                  {result.interval_kelvin.map((v) => v.toFixed(2)).join(" – ")}{" "}
                  K
                </strong>
              </div>
            )}
          </motion.div>
          <Distribution data={data} result={result} />
          {result ? (
            <>
              {result.interval_kelvin[0] < 0 && (
                <p>Negative bounds are statistical artifacts.</p>
              )}
              {result.warnings.map((w) => (
                <p className="warn" key={w}>
                  {w}
                </p>
              ))}
              {result.outside_features.length > 0 && (
                <details>
                  <summary>Outside training ranges</summary>
                  {result.outside_features.join(", ")}
                </details>
              )}
            </>
          ) : (
            <p>
              Enter a formula and select Predict to see the estimate and
              uncertainty interval.
            </p>
          )}
        </article>
      </div>
      {result && <TrainingPanel data={result.evidence} />}
      <p>
        CRYOS assumes the material superconducts. The interval targets 90%
        coverage across element sets, not individual formulas.
      </p>
    </>
  );
}
function Archive({ choose }: { choose: (s: string) => void }) {
  const [q, set] = useState(""),
    [page, go] = useState(1),
    [data, update] = useState<{ total: number; rows: [string, number][] }>(),
    [error, fail] = useState(false);
  useEffect(() => {
    let active = true;
    update(undefined);
    fail(false);
    const timer = setTimeout(
      () =>
        get<NonNullable<typeof data>>(
          "/materials?page=" + page + "&q=" + encodeURIComponent(q),
        )
          .then((r) => active && update(r))
          .catch(() => active && fail(true)),
      150,
    );
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [q, page]);
  return (
    <>
      <small>02 / Materials</small>
      <h1>Material explorer</h1>
      <p>
        21,263 UCI measurements · Search is case-sensitive. Repeated formulas
        may have different measured temperatures.
      </p>
      <input
        aria-label="Search formulas"
        maxLength={128}
        placeholder="Search formula text, e.g. Cu"
        value={q}
        onChange={(e) => {
          go(1);
          set(e.target.value);
        }}
      />
      {error ? (
        "Archive unavailable"
      ) : !data ? (
        " Searching…"
      ) : (
        <>
          <p>{data.total.toLocaleString("en-US")} matching observations</p>
          <article className="archive">
            <div className="row labels">
              <span>Formula</span>
              <span>
                Measured T<sub>c</sub>
              </span>
              <span>Prediction</span>
            </div>
            {data.rows.map(([s, t], i) => (
              <div className="row" key={i}>
                <span>{s}</span>
                <strong>{t} K</strong>
                <button onClick={() => choose(s)}>Open in lab</button>
              </div>
            ))}
          </article>
          <div className="flex items-center gap-4 mt-4">
            <button disabled={page === 1} onClick={() => go(page - 1)}>
              Previous
            </button>
            Page {page}
            <button
              disabled={page * 20 >= data.total}
              onClick={() => go(page + 1)}
            >
              Next
            </button>
          </div>
        </>
      )}
    </>
  );
}
function descriptorLabel(key: string) {
  const names: Record<string, string> = {
    range_ThermalConductivity: "Thermal conductivity · range",
    wtd_gmean_ThermalConductivity: "Thermal conductivity · w. geom. mean",
    wtd_std_ElectronAffinity: "Electron affinity · w. SD",
    wtd_std_ThermalConductivity: "Thermal conductivity · w. SD",
    wtd_mean_ThermalConductivity: "Thermal conductivity · w. mean",
    range_atomic_radius: "Atomic radius · range",
    wtd_mean_Valence: "Valence · w. mean",
    wtd_gmean_Valence: "Valence · w. geom. mean",
  };
  return names[key] ?? key.replaceAll("_", " ");
}

function Research({ data }: { data: DataSet }) {
  const [split, select] = useState("Unseen element sets"),
    ref = useRef<HTMLDivElement>(null);
  const [error, fail] = useState(false);
  useEffect(() => {
    const el = ref.current!;
    let active = true,
      clean = () => {};
    import("plotly.js-basic-dist-min")
      .then(({ default: P }) => {
        if (!active) return;
        const items = Object.entries(data.study.mean_absolute_shap)
          .sort((a, b) => b[1] - a[1])
          .slice(0, 8)
          .reverse();
        clean = () => P.purge(el);
        return P.newPlot(
          el,
          [
            {
              x: items.map((v) => v[1]),
              y: items.map((v) => descriptorLabel(v[0])),
              type: "bar",
              orientation: "h",
              marker: {
                color: items.map((_, i) =>
                  i === items.length - 1 ? "#8cb9cc" : "#63696d",
                ),
              },
            },
          ],
          {
            height: 340,
            margin: { t: 10, b: 44, r: 15, l: 10 },
            font: {
              color: "#ddd",
              size: 12,
              family: "Inter Tight Variable, sans-serif",
            },
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            yaxis: {
              automargin: true,
              ticks: "outside",
              tickcolor: "transparent",
              ticklen: 8,
            },
            xaxis: {
              gridcolor: "#353535",
              title: { text: "Mean absolute contribution (K)" },
            },
          },
          { responsive: true, displayModeBar: false },
        );
      })
      .catch(() => fail(true));
    return () => {
      active = false;
      clean();
    };
  }, [data]);
  return (
    <>
      <small>03 / Research</small>
      <h1>Model evaluation</h1>
      <p>
        The live XGBoost predictor scored {data.rmse.toFixed(2)} K RMSE on
        unseen element sets, with {(data.coverage * 100).toFixed(1)}% observed
        group coverage.
      </p>
      <section className="research">
        <article>
          <div className="flex justify-between gap-3 flex-wrap">
            <strong>Benchmark results</strong>
            <select
              aria-label="Test split"
              value={split}
              onChange={(e) => select(e.target.value)}
            >
              {Object.keys(data.scores).map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
          </div>
          <div className="overflow-auto">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>MAE (K)</th>
                  <th>RMSE (K)</th>
                  <th>R²</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.scores[split])
                  .sort((a, b) => a[1][1] - b[1][1])
                  .map(([name, s]) => (
                    <tr key={name}>
                      <td>{name}</td>
                      {s.map((z, i) => (
                        <td key={i}>{z.toFixed(i === 2 ? 3 : 2)}</td>
                      ))}
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </article>
        <article>
          <strong>Feature contributions</strong>
          <p>
            TreeSHAP · Eight largest average contributions across 512 test rows.
            These describe XGBoost predictions and cannot establish physical
            causes.
          </p>
          <div className="overflow-auto">
            <div ref={ref} style={{ minWidth: 310 }} />
          </div>
          {error && (
            <p>Chart unavailable. Export the results to inspect the values.</p>
          )}
        </article>
      </section>
      <button
        className="mt-5"
        onClick={() =>
          save(
            { ...data, score_order: ["MAE K", "RMSE K", "R²"] },
            "cryos-research",
          )
        }
      >
        Export research JSON ↓
      </button>
    </>
  );
}
const pages = ["Home", "Prediction lab", "Materials", "Research"];
function Mark() {
  return (
    <svg viewBox="0 0 40 40" aria-hidden="true" width="32" height="32">
      {Array.from({ length: 25 }, (_, i) => {
        const x = (i % 5) - 2,
          y = Math.floor(i / 5) - 2;
        return (
          <circle
            key={i}
            cx={20 + 7 * x}
            cy={20 + 7 * y}
            r={Math.max(0.5, 3.35 - 0.4 * (x * x + y * y))}
            fill={x === 0 && y === 0 ? "#fff" : "currentColor"}
          />
        );
      })}
    </svg>
  );
}

function Home({
  go,
  reduced,
}: {
  go: (page: number) => void;
  reduced: boolean;
}) {
  const [paused, pause] = useState(false);
  return (
    <>
      <section className="cover">
        <Halftone still={reduced || paused} />
        <motion.div
          className="intro"
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55 }}
        >
          <h1>cryos</h1>
          <p>Superconducting materials laboratory</p>
          <motion.button
            className="launch"
            whileHover={{ y: -2 }}
            whileTap={{ scale: 0.98 }}
            onClick={() => go(1)}
          >
            Open prediction lab <span>↗</span>
          </motion.button>
        </motion.div>
        <div className="coverBase">
          <a href="#overview">Explore the data ↓</a>
          {!reduced && (
            <button onClick={() => pause(!paused)}>
              {paused ? "Play animation" : "Pause animation"}
            </button>
          )}
        </div>
      </section>
      <section className="overview" id="overview">
        <small>CRYOS / Overview</small>
        <h2>From chemical formula to critical temperature.</h2>
        <p>
          Estimate when a known superconductor enters its superconducting state.
          Compare the estimate with recorded measurements and check which
          materials the model saw during training.
        </p>
        <div className="directory">
          {["81 descriptors", "21,263 measurements", "7 models"].map(
            (label, i) => (
              <motion.button
                key={label}
                onClick={() => go(i + 1)}
                whileHover={{ y: -3 }}
              >
                <span>{pages[i + 1]} ↗</span>
                <strong>{label}</strong>
              </motion.button>
            ),
          )}
        </div>
      </section>
    </>
  );
}
function App() {
  const [page, set] = useState(0),
    [formula, choose] = useState("MgB2"),
    [data, load] = useState<DataSet>(),
    [error, fail] = useState(false);
  const [reduced, setReduced] = useState(
    () => window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const change = () => setReduced(query.matches);
    query.addEventListener("change", change);
    return () => query.removeEventListener("change", change);
  }, []);
  const scroll = useRef<Lenis | null>(null);
  useEffect(() => {
    if (reduced) return;
    const lenis = new Lenis({
      autoRaf: true,
      lerp: 0.115,
      anchors: true,
      allowNestedScroll: true,
    });
    scroll.current = lenis;
    return () => {
      lenis.destroy();
      scroll.current = null;
    };
  }, [reduced]);
  useEffect(() => {
    get<DataSet>("/research")
      .then(load)
      .catch(() => fail(true));
  }, []);
  function top() {
    if (scroll.current)
      scroll.current.scrollTo(0, { immediate: true, force: true });
    else window.scrollTo(0, 0);
  }
  function go(i: number) {
    if (location.hash)
      history.replaceState(null, "", location.pathname + location.search);
    if (page === i) top();
    set(i);
  }
  return (
    <MotionConfig reducedMotion={reduced ? "always" : "never"}>
      <main>
        <header>
          <button
            className="brand"
            aria-label="CRYOS home"
            onClick={() => go(0)}
          >
            <Mark />
            CRYOS
          </button>
          <nav aria-label="Sections">
            {pages.map((s, i) => (
              <button key={s} aria-pressed={page === i} onClick={() => go(i)}>
                {s}
                {page === i && (
                  <motion.span
                    layoutId="indicator"
                    className="indicator"
                    transition={{ type: "spring", stiffness: 380, damping: 35 }}
                  />
                )}
              </button>
            ))}
          </nav>
          <a href="/docs">API docs ↗</a>
        </header>
        <AnimatePresence mode="wait" onExitComplete={top}>
          <motion.div
            className={page ? "workspace" : "landing"}
            key={page}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -5 }}
            transition={{ duration: reduced ? 0 : 0.19 }}
          >
            {page === 0 ? (
              <Home go={go} reduced={reduced} />
            ) : error ? (
              <p role="alert">
                Could not reach the CRYOS API. Reload after starting the server.
              </p>
            ) : !data ? (
              <p>Connecting…</p>
            ) : page === 1 ? (
              <Lab initial={formula} data={data} />
            ) : page === 2 ? (
              <Archive
                choose={(s) => {
                  choose(s);
                  go(1);
                }}
              />
            ) : (
              <Research data={data} />
            )}
          </motion.div>
        </AnimatePresence>
        <footer>
          <span>CRYOS</span>
          <a href="https://archive.ics.uci.edu/dataset/464/superconductivty+data">
            UCI Superconductivity Data · K. Hamidieh, 2018
          </a>
          <span>CC BY 4.0 · Adapted measurements</span>
        </footer>
      </main>
    </MotionConfig>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
