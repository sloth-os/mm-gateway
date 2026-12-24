import { useRef, useState } from "react";
import { Clock3, Copy, KeyRound } from "lucide-react";
import type { Key, UsageList } from "./sdk/management";
import { number, usd } from "./format";

type Usage = UsageList["data"][number]["usage"];
const fields = [
  ["total_cost_limit_usd", "Total cost limit (USD)"],
  ["total_request_limit", "Total request limit"],
  ["rate_limit_rpm", "Rate limit (requests/min)"],
] as const;

export function TokenField({
  value,
  preserve,
  onChange,
}: {
  value: string;
  preserve: boolean;
  onChange: (value: string) => void;
}) {
  const [notice, setNotice] = useState("");
  const token = value === "[redacted]" ? "" : value;
  function update(next: string) {
    setNotice("");
    onChange(next || (preserve ? "[redacted]" : ""));
  }
  function generate() {
    const bytes = crypto.getRandomValues(new Uint8Array(32));
    update(
      "mm_" +
        Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join(
          "",
        ),
    );
  }
  async function copy() {
    try {
      await navigator.clipboard.writeText(token);
      setNotice("Token copied.");
    } catch {
      setNotice(
        "Clipboard access is unavailable. Copy the new token from Full JSON before saving.",
      );
    }
  }
  return (
    <div className="token-field">
      <label className="field">
        API token
        <input
          type="password"
          autoComplete="new-password"
          value={token}
          placeholder={
            preserve
              ? "Leave blank to preserve credential"
              : "Enter or generate a token"
          }
          onChange={(event) => update(event.target.value)}
        />
      </label>
      <div>
        {token ? (
          <button type="button" className="text-button" onClick={copy}>
            <Copy size={13} /> Copy token
          </button>
        ) : (
          <button type="button" className="text-button" onClick={generate}>
            <KeyRound size={13} /> Generate token
          </button>
        )}
        <span aria-live="polite">
          {notice ||
            (token
              ? "Save a copy now. The gateway hides the token after saving."
              : preserve
                ? "Generating a token rotates this key when you save."
                : "A blank token allows unauthenticated access.")}
        </span>
      </div>
    </div>
  );
}

const localZone = Intl.DateTimeFormat().resolvedOptions().timeZone;
const expiryFormat = new Intl.DateTimeFormat(undefined, {
  year: "numeric",
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  second: "2-digit",
  timeZoneName: "short",
});

function localDateTime(date: Date) {
  const local = new Date(date.getTime() - date.getTimezoneOffset() * 60000);
  return local.toISOString().slice(0, 19);
}

export function ExpiryField({
  value,
  onChange,
}: {
  value: Key["expires_at"];
  onChange: (value: string | null) => void;
}) {
  const instant = value ? new Date(value) : null;
  const valid = instant && Number.isFinite(instant.getTime());
  const field = useRef<HTMLInputElement>(null);
  return (
    <div className="expiry-field">
      <label className="field">
        Expiry time
        <input
          type="datetime-local"
          step="1"
          aria-describedby="expiry-help"
          ref={field}
          defaultValue={valid ? localDateTime(instant) : ""}
          onChange={(event) => {
            const input = event.currentTarget;
            const date = new Date(input.value);
            input.setCustomValidity("");
            if (!input.value) return onChange(null);
            // The local clock can skip an hour when daylight saving starts.
            if (
              !Number.isFinite(date.getTime()) ||
              !localDateTime(date).startsWith(input.value)
            ) {
              input.setCustomValidity("Choose a valid local date and time.");
              return;
            }
            onChange(date.toISOString());
          }}
        />
      </label>
      <div>
        <span id="expiry-help">
          {localZone} ·{" "}
          {!value
            ? "Leave blank for no expiry."
            : !valid
              ? "Enter a valid date and time."
              : instant.getTime() <= Date.now()
                ? "This time has passed. Saving will block new requests."
                : "New requests stop at this time."}
        </span>
        {value && (
          <button
            type="button"
            className="text-button"
            onClick={() => {
              if (field.current) {
                field.current.setCustomValidity("");
                field.current.value = "";
              }
              onChange(null);
            }}
          >
            Clear expiry
          </button>
        )}
      </div>
    </div>
  );
}

export function LimitFields({
  draft,
  onChange,
}: {
  draft: Key;
  onChange: (name: string, value: number | null) => void;
}) {
  return (
    <fieldset className="limit-fields">
      <legend>Usage limits</legend>
      <div>
        {fields.map(([name, label]) => (
          <label key={name} className="field">
            {label}
            <input
              type="number"
              min={name === "rate_limit_rpm" ? 1 : 0}
              step={name === "total_cost_limit_usd" ? "any" : 1}
              max={
                name === "total_cost_limit_usd"
                  ? undefined
                  : Number.MAX_SAFE_INTEGER
              }
              value={draft[name] ?? ""}
              placeholder="Unlimited"
              onChange={(event) =>
                onChange(
                  name,
                  event.target.value === "" ? null : event.target.valueAsNumber,
                )
              }
            />
          </label>
        ))}
      </div>
      <p>
        Leave a field blank for no limit. Spend includes generation
        reservations. Each create or proxy request counts once. The rate covers
        the last 60 seconds.
      </p>
      {draft.budget?.period === "total" && draft.budget.limit_usd != null && (
        <p>
          The existing total budget of {usd(draft.budget.limit_usd)} also
          applies. The lower limit wins.
        </p>
      )}
    </fieldset>
  );
}

export function quotaStatus(usage: Usage) {
  if (usage.requests.remaining === 0) return "Request limit reached";
  if (usage.total.remaining_usd === 0) return "Cost limit reached";
  if (usage.key.remaining_usd === 0) return "Budget reached";
  if (usage.requests.rate_remaining === 0) return "Rate limited";
  return null;
}

function Meter({
  label,
  used,
  limit,
  remaining,
  money = false,
  note,
}: {
  label: string;
  used: number;
  limit?: number | null;
  remaining?: number | null;
  money?: boolean;
  note?: string;
}) {
  const format = money ? usd : number;
  const ratio = limit == null ? 0 : limit === 0 ? 1 : Math.min(1, used / limit);
  return (
    <div
      className="quota-meter"
      data-state={remaining === 0 ? "full" : ratio >= 0.8 ? "near" : "normal"}
    >
      <div>
        <span>{label}</span>
        <strong>
          {format(used)} / {limit == null ? "Unlimited" : format(limit)}
        </strong>
      </div>
      {limit != null && (
        <div className="volume-track" aria-hidden="true">
          <span style={{ width: ratio * 100 + "%" }} />
        </div>
      )}
      <small>
        {remaining != null && format(remaining) + " remaining"}
        {remaining != null && note && " · "}
        {note}
      </small>
    </div>
  );
}

export function KeyLimits({
  usage,
  compact = false,
}: {
  usage: Usage;
  compact?: boolean;
}) {
  const { total, requests } = usage;
  const warning = !usage.expired && quotaStatus(usage);
  return (
    <div className={compact ? "quota-strip compact" : "quota-strip"}>
      <Meter
        label="Total cost"
        used={total.spent_usd + total.reserved_usd}
        limit={total.limit_usd}
        remaining={total.remaining_usd}
        money
        note={
          total.reserved_usd ? usd(total.reserved_usd) + " reserved" : undefined
        }
      />
      <Meter
        label="Total requests"
        used={requests.used}
        limit={requests.limit}
        remaining={requests.remaining}
      />
      <Meter
        label="Last 60 seconds"
        used={requests.last_minute}
        limit={requests.rate_limit_rpm}
        remaining={requests.rate_remaining}
        note={
          requests.retry_after_seconds
            ? "Slot opens in " + requests.retry_after_seconds + "s"
            : undefined
        }
      />
      {usage.expires_at && (
        <div className="key-expiry" data-expired={usage.expired}>
          <Clock3 size={13} />
          {usage.expired ? "Expired" : "Expires"}{" "}
          <time dateTime={usage.expires_at}>
            {expiryFormat.format(new Date(usage.expires_at))}
          </time>
        </div>
      )}
      {warning && <strong className="quota-alert">{warning}</strong>}
    </div>
  );
}
