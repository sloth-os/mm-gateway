import { useState } from "react";
import { Activity, ArrowRight, Search } from "lucide-react";
import { duration, number, usd } from "./format";
import type { Metrics } from "./sdk/management";

type Sample = Metrics["resources"][number];
type Kind = Sample["kind"];
export type ActivityFilter = { kind: Kind; search: string };

const kinds: Record<Kind, string> = {
  key: "API keys",
  backend: "Backends",
  account: "Backend accounts",
  model: "Models",
  alias: "Model aliases",
  modality: "Modalities",
  profile: "Routing profiles",
  proxy: "Proxies",
  proxy_account: "Proxy accounts",
  plugin: "Plugins",
  route: "HTTP routes",
};

const explanations: Record<Kind, string> = {
  key: "Generation and proxy requests. Rejections include requests blocked by limits.",
  backend: "Each upstream generation attempt counts, including retries.",
  account: "Generation attempts by credential and backend.",
  model: "Generation attempts by resolved model and modality.",
  alias: "Generation requests by the alias the client selected.",
  modality: "Each generation request counts once, even after retries.",
  profile: "Generation requests using named routing profiles.",
  proxy: "HTTP forwards and WebSocket sessions. Retries count once.",
  proxy_account:
    "Individual upstream attempts, including retries and WebSocket handshakes.",
  plugin:
    "Individual hook calls, including failures that allowed the request through.",
  route:
    "Completed HTTP requests by method and route, including polls and retries.",
};

const successRate = (row: Sample) => {
  const completed = row.succeeded + row.failed + row.rejected;
  return completed ? number((100 * row.succeeded) / completed) + "%" : "—";
};

export function ActivitySummary({
  row,
  onOpen,
}: {
  row: Sample;
  onOpen: (filter: ActivityFilter) => void;
}) {
  return (
    <button
      className="activity-summary"
      aria-label={"View activity for " + row.name}
      onClick={() => onOpen({ kind: row.kind, search: row.name })}
    >
      <Activity size={15} />
      {row.requests ? (
        <span>
          <b>{number(row.requests)}</b>{" "}
          {row.kind === "backend" ? "attempts" : "requests"} ·{" "}
          <b>{number(row.in_flight)}</b> active
          <small>
            {number(row.failed)} failed · {number(row.rejected)} rejected ·{" "}
            {duration(row.mean_duration_s)} avg
          </small>
        </span>
      ) : (
        <span>No activity since startup</span>
      )}
      <ArrowRight size={14} />
    </button>
  );
}

export function ResourceActivity({
  resources,
  initial,
}: {
  resources: Sample[];
  initial: ActivityFilter;
}) {
  const [kind, setKind] = useState(initial.kind);
  const [search, setSearch] = useState(initial.search);
  const [problems, setProblems] = useState(false);
  const [limit, setLimit] = useState(12);
  const query = search.trim().toLowerCase();
  const rows = resources
    .filter(
      (row) =>
        row.kind === kind &&
        (!problems || row.failed + row.rejected > 0) &&
        [row.name, row.parent].some((v) => v?.toLowerCase().includes(query)),
    )
    .sort((a, b) => b.requests - a.requests || a.name.localeCompare(b.name));
  const max = rows[0]?.requests || 1;
  const attempts = ["backend", "model", "account", "proxy_account"].includes(
    kind,
  );
  const countLabel = attempts
    ? "Attempts"
    : kind === "plugin"
      ? "Hook calls"
      : "Requests";
  const tracksActive = !["route", "proxy_account", "plugin"].includes(kind);
  const billable = !["plugin", "proxy", "proxy_account", "route"].includes(
    kind,
  );
  return (
    <section className="panel activity-panel" aria-label="Resource activity">
      <div className="panel-heading">
        <div>
          <h2>Resource activity</h2>
          <span>Since startup · {explanations[kind]}</span>
        </div>
      </div>
      <div className="activity-toolbar">
        <select
          aria-label="Resource type"
          value={kind}
          onChange={(event) => {
            setKind(event.target.value as Kind);
            setSearch("");
            setLimit(12);
          }}
        >
          {Object.entries(kinds).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
        <div className="search">
          <Search size={15} />
          <input
            type="search"
            aria-label="Search activity"
            placeholder={"Search " + kinds[kind].toLowerCase() + "…"}
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </div>
        <label>
          <input
            type="checkbox"
            checked={problems}
            onChange={(event) => setProblems(event.target.checked)}
          />
          Failures or rejections
        </label>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>{kinds[kind]}</th>
              <th>{countLabel}</th>
              {tracksActive && <th>In flight</th>}
              <th>Success</th>
              <th>Failed</th>
              {tracksActive && <th>Rejected</th>}
              <th>Avg. time</th>
              {billable && <th>Spend</th>}
              <th>Last activity</th>
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, limit).map((row) => (
              <tr key={JSON.stringify([kind, row.name, row.parent])}>
                <td className="activity-name">
                  <strong>{row.name}</strong>
                  {row.parent && (
                    <span className="cell-secondary">{row.parent}</span>
                  )}
                </td>
                <td data-label={countLabel}>
                  <strong>{number(row.requests)}</strong>
                  <div className="volume-track">
                    <span style={{ width: (row.requests / max) * 100 + "%" }} />
                  </div>
                </td>
                {tracksActive && (
                  <td data-label="In flight">{number(row.in_flight)}</td>
                )}
                <td data-label="Success">
                  {successRate(row)}
                  <span className="cell-secondary">
                    {number(row.succeeded)} succeeded
                  </span>
                </td>
                <td
                  data-label="Failed"
                  className={row.failed ? "problem-count" : ""}
                >
                  {number(row.failed)}
                </td>
                {tracksActive && (
                  <td
                    data-label="Rejected"
                    className={row.rejected ? "problem-count" : ""}
                  >
                    {number(row.rejected)}
                  </td>
                )}
                <td data-label="Avg. time">{duration(row.mean_duration_s)}</td>
                {billable && <td data-label="Spend">{usd(row.spent_usd)}</td>}
                <td data-label="Last activity" className="cell-date">
                  {row.last_seen
                    ? new Date(row.last_seen * 1000).toLocaleString()
                    : "No activity"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!rows.length && (
        <p className="activity-empty">
          No matching {kinds[kind].toLowerCase()}.
        </p>
      )}
      {rows.length > limit && (
        <div className="pagination">
          Showing {limit} of {number(rows.length)}
          <button className="secondary" onClick={() => setLimit(limit + 24)}>
            Show more
          </button>
        </div>
      )}
    </section>
  );
}
