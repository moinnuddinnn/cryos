import { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

type Evidence = {
  system_in_training: boolean;
  composition_in_training: boolean;
  training_count: number;
  archive_count: number;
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
  const kelvin = (v: number | null) => v === null ? "—" : v.toFixed(2) + " K";
  return (
    <article className="evidence" aria-label="Training data">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <small>TRAINING DATA</small>
        <strong>{status}</strong>
      </div>
      <dl>
        <div><dt>Training rows</dt><dd>{data.training_count}</dd></div>
        <div><dt>Archive rows</dt><dd>{data.archive_count}</dd></div>
        <div><dt>Element set in training</dt><dd>{data.system_in_training ? "Yes" : "No"}</dd></div>
        {data.range_kelvin && <>
          <div><dt>Measured mean</dt><dd>{kelvin(data.mean_kelvin)}</dd></div>
          <div><dt>Measured range</dt><dd>{data.range_kelvin.map(v => v.toFixed(2)).join("–")} K</dd></div>
          <div><dt>Gap from mean</dt><dd>{kelvin(data.absolute_mean_gap_kelvin)}</dd></div>
          <div><dt>Mean absolute error</dt><dd>{kelvin(data.mae_kelvin)}</dd></div>
        </>}
      </dl>
      <p>{data.composition_in_training
        ? "The model trained on these measurements. This comparison does not test generalization."
        : data.archive_count
          ? "The archive contains this composition, but the model did not train on it."
          : "No measurements match these element ratios in the UCI archive."}
        {data.archive_count > 0 && " Mean absolute error averages the distance to each measurement. Both errors use the unrounded prediction."}
      </p>
    </article>
  );
}

type Result = {
  evidence: Evidence;
  formula: string;
  tc_kelvin: number;
  interval_kelvin: number[];
  warnings: string[];
  outside_features: string[];
  system: string;
};
type DataSet = {
  elements: string[];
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
function Lattice() {
  const points = Array.from({ length: 48 }, (_, i) => {
    const x = i % 4,
      y = Math.floor(i / 4) % 4,
      z = Math.floor(i / 16);
    return [125 + 59 * x - 34 * y + 7 * z, 18 + 17 * x + 28 * y + 57 * z];
  });
  return (
    <svg className="lattice" aria-hidden="true" viewBox="0 0 360 280">
      <defs>
        {["#bcbcbc", "#ff803e"].map((c, i) => (
          <radialGradient key={i} id={"g" + i} cx=".3" cy=".23" r=".8">
            <stop stopColor="white" />
            <stop offset=".4" stopColor={c} />
            <stop offset="1" stopColor={i ? "#8d2904" : "#232323"} />
          </radialGradient>
        ))}
      </defs>
      {points.map(([x, y], i) => (
        <g key={i} opacity={0.5 + (0.5 * i) / 48}>
          {[1, 4, 16].map((j) =>
            points[i + j] &&
            !((j === 1 && i % 4 === 3) || (j === 4 && i % 16 >= 12)) ? (
              <line
                key={j}
                x1={x}
                y1={y}
                x2={points[i + j][0]}
                y2={points[i + j][1]}
                stroke="#d4d4d4"
                strokeWidth=".85"
              />
            ) : null,
          )}
          <circle
            cx={x}
            cy={y}
            r={i % 5 ? 6 : 11}
            fill={"url(#g" + (i % 5 ? 0 : 1) + ")"}
          />
        </g>
      ))}
    </svg>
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
  return (
    <>
      <section className="hero">
        <Lattice />
        <small>01 / MATERIALS LAB</small>
        <h1>Predict the transition<span>.</span></h1>
        <p>
          Estimate the critical temperature of a superconductor from its
          chemical formula.
        </p>
      </section>
      <div className="grid gap-5 md:grid-cols-[1.3fr_1fr]">
        <article>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              run();
            }}
          >
            <label htmlFor="formula">Chemical formula</label>
            <div className="flex gap-2 my-4 flex-wrap">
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
          <div className="flex gap-2 flex-wrap">
            {["MgB2", "YBa2Cu3O7", "Nb3Sn"].map((s) => (
              <button disabled={busy} key={s} onClick={() => edit(s)}>
                {s}
              </button>
            ))}
            <button disabled={busy} onClick={() => edit("")}>
              Clear
            </button>
          </div>
          {error && <p role="alert">{error}</p>}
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
        <article aria-live="polite">
          <small>ESTIMATED T<sub>c</sub> / KELVIN</small>
          <h2>{result ? result.tc_kelvin.toFixed(2) + " K" : "— K"}</h2>
          {result ? (
            <>
              <strong>
                {result.formula} · {result.system}
              </strong>
              <p>
                90% group interval ·{" "}
                {result.interval_kelvin.map((v) => v.toFixed(2)).join(" to ")} K
              </p>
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
              <button onClick={() => save(result, "cryos-prediction")}>
                Export prediction ↓
              </button>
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
        Assumes superconductivity. A prediction cannot establish whether a
        material superconducts. Coverage applies to groups, not individual
        formulas.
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
          <article>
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
              y: items.map((v) => v[0].replaceAll("_", " ")),
              type: "bar",
              orientation: "h",
              marker: { color: "#ff783b" },
            },
          ],
          {
            height: 340,
            margin: { t: 10, b: 44, r: 15, l: 10 },
            font: { color: "#ddd", size: 11 },
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            yaxis: { automargin: true },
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
      <h1>Research dashboard</h1>
      <p>
        The live predictor uses regenerated inputs. Its grouped RMSE is{" "}
        {data.rmse.toFixed(2)} K with {(data.coverage * 100).toFixed(1)}%
        observed group coverage.
      </p>
      <article>
        <div className="flex justify-between gap-3 flex-wrap">
          <strong>Original benchmark</strong>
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
      <article className="mt-5">
        <strong>What influenced the study model?</strong>
        <p>
          TreeSHAP · Eight largest average contributions across 512 test rows.
          These describe XGBoost predictions and cannot establish physical
          causes.
        </p>
        <div className="overflow-auto"><div ref={ref} style={{minWidth: 460}} /></div>
        {error && (
          <p>Chart unavailable. Export the results to inspect the values.</p>
        )}
      </article>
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
const pages = ["Prediction lab", "Materials", "Research"];
function App() {
  const [page, set] = useState(0),
    [formula, choose] = useState("MgB2"),
    [data, load] = useState<DataSet>(),
    [error, fail] = useState(false);
  useEffect(() => {
    get<DataSet>("/research")
      .then(load)
      .catch(() => fail(true));
  }, []);
  return (
    <main>
      <header>
        <b><i aria-hidden="true" />CRYOS</b>
        <nav>
          {pages.map((s, i) => (
            <button aria-pressed={page === i} key={s} onClick={() => set(i)}>
              {s}
            </button>
          ))}
        </nav>
        <a href="/docs">API ↗</a>
      </header>
      {error ? (
        <p role="alert">
          Could not reach the CRYOS API. Reload after starting the server.
        </p>
      ) : !data ? (
        <p>Connecting…</p>
      ) : page === 0 ? (
        <Lab initial={formula} data={data} />
      ) : page === 1 ? (
        <Archive
          choose={(s) => {
            choose(s);
            set(0);
            window.scrollTo(0, 0);
          }}
        />
      ) : (
        <Research data={data} />
      )}
      <footer>
        CRYOS &nbsp; / &nbsp;{" "}
        <a href="https://archive.ics.uci.edu/dataset/464/superconductivty+data">
          UCI Superconductivity Data · K. Hamidieh, 2018
        </a>{" "}
        · CC BY 4.0 · Adapted measurements
      </footer>
    </main>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
