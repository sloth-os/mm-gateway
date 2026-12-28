import { useEffect, useRef, useState } from "react";
import { Loader2, Plus, RefreshCw, Trash2 } from "lucide-react";
import axios from "axios";
import {
  ManagementApi,
  type Backend,
  type ModelCatalog,
  type ModelDiscovery,
} from "./sdk/management";
import { ConfigurationExample } from "./ConfigurationExample";

type Modality = "image" | "video" | "music" | "audio" | "transcription";
type ModelKind = Modality | "voice_design";
type Models = Partial<Record<ModelKind, string[]>>;
const kindName = (kind: ModelKind) =>
  kind === "voice_design" ? "voice design" : kind;
const modalities: Modality[] = [
  "image",
  "video",
  "music",
  "audio",
  "transcription",
];
const validId = (id: string) =>
  id.length > 0 &&
  id.length <= 256 &&
  !/\s/.test(id) &&
  id.toLowerCase() !== "auto";
const message = (error: unknown) =>
  axios.isAxiosError(error)
    ? error.response?.data?.detail || error.message
    : error instanceof Error
      ? error.message
      : "Could not load models.";

export function withoutVoiceDesignPin(extra: Backend["extra"]) {
  if (!extra?.voice_design_model) return extra;
  const next = { ...extra };
  delete next.voice_design_model;
  return next;
}

export function BackendModelsEditor({
  api,
  backend,
  onChange,
}: {
  api: ManagementApi;
  backend: Backend;
  onChange: (backend: Backend) => void;
}) {
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [catalogError, setCatalogError] = useState("");
  const [discovered, setDiscovered] = useState<ModelDiscovery | null>(null);
  const [discovering, setDiscovering] = useState(false);
  const [error, setError] = useState("");
  const [modality, setModality] = useState<ModelKind>("image");
  const [manual, setManual] = useState("");
  const [alias, setAlias] = useState("");
  const [target, setTarget] = useState("");
  const [search, setSearch] = useState("");
  const discoveryRequest = useRef(0);
  const discoveryIdentity = JSON.stringify([
    backend.type,
    backend.base_url,
    backend.api_key,
    backend.credentials,
    backend.extra,
  ]);

  useEffect(() => {
    let alive = true;
    void api
      .getManagementBuiltinModels(backend.type)
      .then(({ data }) => {
        if (!alive) return;
        setCatalog(data);
        const supported = modalities.filter((item) => item in data.models);
        setModality(supported[0] || "image");
      })
      .catch((cause) => {
        if (alive) setCatalogError(message(cause));
      });
    return () => {
      alive = false;
    };
  }, [api, backend.type]);

  useEffect(() => {
    discoveryRequest.current += 1;
    setDiscovered(null);
    setDiscovering(false);
    return () => {
      discoveryRequest.current += 1;
    };
  }, [discoveryIdentity]);

  const defaults: Models = { ...catalog?.models };
  for (const item of modalities) {
    const pinned = backend.extra?.[`${item}_model`];
    if (typeof pinned === "string" && item in defaults)
      defaults[item] = [...new Set([...(defaults[item] || []), pinned])];
  }
  if (backend.extra?.audio_only || backend.extra?.transcription_only)
    for (const item of ["image", "video", "music"] as const)
      delete defaults[item];
  if (backend.extra?.transcription_only) delete defaults.audio;
  const supported = catalog
    ? modalities.filter((item) => item in defaults)
    : modalities;
  const designs = supported.includes("audio")
    ? catalog?.voice_design_models
    : null;
  const kinds: ModelKind[] = designs
    ? [...supported, "voice_design"]
    : supported;
  const configured = backend.extra?.voice_design_model;
  const pin = designs && typeof configured === "string" ? configured : "";
  const automatic = backend.models == null && !pin;
  const active: Models = backend.models ?? defaults;
  const chosenModality = kinds.includes(modality)
    ? modality
    : kinds[0] || "image";
  // Design IDs are public for voice design only. Keep them out of speech aliases.
  const activeIds = [
    ...new Set(modalities.flatMap((item) => active[item] || [])),
  ];
  const aliases = backend.model_aliases || {};
  const chosenTarget = activeIds.includes(target) ? target : activeIds[0] || "";

  function selected(kind: ModelKind): string[] {
    if (kind === "voice_design" && !active.voice_design) {
      // Older configurations may pin one design ID or leave the choice to the provider.
      if (backend.models && !active.audio?.length) return [];
      return pin ? [pin] : designs || [];
    }
    return active[kind] || [];
  }

  function setProviderDefaults(enabled: boolean) {
    // Providers with no named design models keep their native design behavior.
    const groups = designs?.length ? kinds : supported;
    onChange({
      ...backend,
      extra: withoutVoiceDesignPin(backend.extra),
      models: enabled
        ? null
        : Object.fromEntries(groups.map((kind) => [kind, []])),
    });
    setError("");
  }

  function toggle(kind: ModelKind, id: string, enabled: boolean) {
    const current = selected(kind);
    const next: Models = {
      ...active,
      [kind]: enabled
        ? [...new Set([...current, id])]
        : current.filter((entry) => entry !== id),
    };
    // Older allowlists infer design defaults from speech. Preserve the checkboxes
    // when removing the last speech model or adding the first one.
    if (
      kind === "audio" &&
      (designs?.length || pin) &&
      !active.voice_design &&
      Boolean(active.audio?.length) !== Boolean(next.audio?.length)
    ) {
      next.voice_design = selected("voice_design");
    }
    onChange({
      ...backend,
      extra:
        kind === "voice_design"
          ? withoutVoiceDesignPin(backend.extra)
          : backend.extra,
      models: next,
    });
    setError("");
  }

  function modelOptions(kind: ModelKind) {
    const builtins =
      kind === "voice_design" ? designs || [] : defaults[kind] || [];
    const checked = selected(kind);
    const options = [...new Set([...builtins, ...checked])];
    if (!options.length) {
      return (
        <p className="field-hint">
          No built-in models. Add an upstream or manual model below.
        </p>
      );
    }
    return options.map((id) => (
      <label className="model-option" key={id}>
        <input
          type="checkbox"
          aria-label={`Activate ${kindName(kind)} model ${id}`}
          checked={checked.includes(id)}
          onChange={(event) => toggle(kind, id, event.target.checked)}
        />
        <code>{id}</code>
        <span>{builtins.includes(id) ? "Built-in" : "Custom"}</span>
      </label>
    ));
  }

  async function discover() {
    if (!backend.name) {
      setError(
        "Enter a backend name and provider credentials before listing upstream models.",
      );
      return;
    }
    const request = ++discoveryRequest.current;
    setDiscovering(true);
    setError("");
    try {
      const result = await api.discoverManagementBackendModels(backend);
      if (request === discoveryRequest.current) setDiscovered(result.data);
    } catch (cause) {
      if (request === discoveryRequest.current) setError(message(cause));
    } finally {
      if (request === discoveryRequest.current) setDiscovering(false);
    }
  }

  return (
    <section className="backend-models" aria-label="Backend models">
      <h3>Active models</h3>
      <p className="field-hint">
        Choose which models clients can use on this backend. Selected IDs also
        drive automatic routing. New model IDs can be added without a gateway
        release.
      </p>
      <label className="check-field">
        <input
          type="checkbox"
          checked={automatic}
          disabled={!catalog}
          onChange={(event) => setProviderDefaults(event.target.checked)}
        />
        Use provider defaults
      </label>
      <p className="field-hint">
        {automatic
          ? "All built-in models are selected. Clear this checkbox to deselect them all, or uncheck individual models."
          : "Only checked models are enabled. Select “Use provider defaults” to restore all built-in models."}
      </p>
      {catalogError && (
        <p className="field-error" role="alert">
          {catalogError}
        </p>
      )}
      {!catalog && !catalogError && (
        <p className="field-hint">Loading built-in models…</p>
      )}
      {supported.map((item) => (
        <fieldset className="model-options" key={item}>
          <legend>{item.charAt(0).toUpperCase() + item.slice(1)} models</legend>
          {modelOptions(item)}
          {item === "audio" && designs && (
            <fieldset className="voice-design-models">
              <legend>Voice design models</legend>
              {modelOptions("voice_design")}
              <p className="field-hint">
                Use these IDs with <code>/v1/voices/designs</code>. You can
                design voices without enabling speech.
                {backend.type === "minimax" &&
                  " MiniMax omits the upstream model when using provider defaults."}
              </p>
            </fieldset>
          )}
        </fieldset>
      ))}
      {!automatic && !activeIds.length && !selected("voice_design").length && (
        <p className="model-notice">
          No models are active. This backend will not accept new generation
          requests.
        </p>
      )}

      <div className="model-toolbar">
        <h4>Discover upstream models</h4>
        <button
          type="button"
          className="secondary"
          disabled={discovering}
          onClick={() => void discover()}
        >
          {discovering ? (
            <Loader2 className="spin" size={15} />
          ) : (
            <RefreshCw size={15} />
          )}{" "}
          List models from backend
        </button>
      </div>
      <p className="field-hint">
        Uses the draft credentials and Base URL without saving, or the first
        configured account in a pool. Discovery only suggests models; select one
        to activate it. If the upstream has no models API, use the built-in list
        or manual entry.
      </p>
      <label className="field">
        Model modality
        <select
          aria-label="Model modality"
          value={chosenModality}
          onChange={(event) => setModality(event.target.value as ModelKind)}
        >
          {kinds.map((item) => (
            <option key={item} value={item}>
              {kindName(item)}
            </option>
          ))}
        </select>
      </label>
      <p className="field-hint">
        Used for manual models and upstream IDs whose modality is unknown.
        Choose the generation endpoint supported by that model.
      </p>
      {discovered && (
        <div className="discovered-models">
          <label className="field">
            Search upstream models
            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Filter model IDs"
            />
          </label>
          <p className="field-hint">
            {discovered.data.length} models returned by the upstream.
          </p>
          <div className="model-results">
            {discovered.data
              .filter((model) =>
                model.id.toLowerCase().includes(search.toLowerCase()),
              )
              .map((model) => {
                const item = designs?.includes(model.id)
                  ? "voice_design"
                  : model.modalities?.find((entry) =>
                      supported.includes(entry),
                    ) || chosenModality;
                return (
                  <label className="model-option" key={model.id}>
                    <input
                      type="checkbox"
                      aria-label={`Activate discovered ${kindName(item)} model ${model.id}`}
                      checked={selected(item).includes(model.id)}
                      onChange={(event) =>
                        toggle(item, model.id, event.target.checked)
                      }
                    />
                    <code>{model.id}</code>
                    <span>{kindName(item)}</span>
                  </label>
                );
              })}
          </div>
          {!discovered.data.length && (
            <p className="field-hint">
              The upstream returned no models. You can still add a model
              manually.
            </p>
          )}
        </div>
      )}
      <div className="model-entry">
        <label className="field">
          Manual model ID
          <input
            value={manual}
            placeholder="e.g. provider-image-next"
            onChange={(event) => setManual(event.target.value)}
          />
        </label>
        <button
          type="button"
          className="secondary"
          disabled={!manual.trim()}
          onClick={() => {
            const id = manual.trim();
            if (!validId(id)) {
              setError("Enter a model ID without spaces; 'auto' is reserved.");
              return;
            }
            toggle(
              designs?.includes(id) ? "voice_design" : chosenModality,
              id,
              true,
            );
            setManual("");
          }}
        >
          <Plus size={15} /> Add model
        </button>
      </div>

      <h3>Model aliases</h3>
      <p className="field-hint">
        Give an active model a stable public name. Requests using the alias are
        sent to its target model on this backend. Clients still need permission
        to use the backend.
      </p>
      {Object.entries(aliases).map(([name, model]) => (
        <div className="model-alias" key={name}>
          <code>{name}</code>
          <span>→</span>
          <select
            aria-label={`Target for alias ${name}`}
            value={model}
            onChange={(event) =>
              onChange({
                ...backend,
                model_aliases: { ...aliases, [name]: event.target.value },
              })
            }
          >
            {[...new Set([model, ...activeIds])].map((id) => (
              <option key={id} value={id}>
                {id}
                {activeIds.includes(id) ? "" : " (inactive)"}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="icon-button danger"
            aria-label={`Remove alias ${name}`}
            onClick={() => {
              const next = { ...aliases };
              delete next[name];
              onChange({ ...backend, model_aliases: next });
            }}
          >
            <Trash2 size={15} />
          </button>
        </div>
      ))}
      <div className="alias-entry">
        <label className="field">
          Model alias
          <input
            value={alias}
            placeholder="e.g. production-image"
            onChange={(event) => setAlias(event.target.value)}
          />
        </label>
        <label className="field">
          Alias target model
          <select
            aria-label="Alias target model"
            value={chosenTarget}
            onChange={(event) => setTarget(event.target.value)}
            disabled={!activeIds.length}
          >
            {!activeIds.length && (
              <option value="">Activate a model first</option>
            )}
            {activeIds.map((id) => (
              <option value={id} key={id}>
                {id}
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="secondary"
          disabled={!alias.trim() || !chosenTarget}
          onClick={() => {
            const name = alias.trim();
            if (
              !validId(name) ||
              name === chosenTarget ||
              name in aliases ||
              activeIds.includes(name)
            ) {
              setError(
                "Choose a unique alias, different from existing models. 'auto' is reserved.",
              );
              return;
            }
            onChange({
              ...backend,
              model_aliases: { ...aliases, [name]: chosenTarget },
            });
            setAlias("");
            setError("");
          }}
        >
          <Plus size={15} /> Add alias
        </button>
      </div>
      {Object.values(aliases).some((model) => !activeIds.includes(model)) && (
        <p className="field-error" role="alert">
          An alias targets an inactive model. Remove that alias or activate its
          target before saving.
        </p>
      )}
      {error && (
        <div className="alert error" role="alert">
          {error}
        </div>
      )}
      <ConfigurationExample
        title="Model selection & alias example"
        value={{
          models: {
            [modalities.find((item) => active[item]?.includes(chosenTarget)) ||
            "image"]: [chosenTarget || "provider-image-next"],
          },
          model_aliases: {
            "production-model": chosenTarget || "provider-image-next",
          },
        }}
      >
        <p>
          Clients send <code>{'{"model":"production-model"}'}</code>. The
          gateway sends{" "}
          <code>
            {JSON.stringify({ model: chosenTarget || "provider-image-next" })}
          </code>{" "}
          to this backend. Keep the alias and change its target when you release
          a new model.
        </p>
        <p>
          This allowlist enables only the selected model and modality. Remove an
          alias before deactivating its target. Discovery never activates models
          automatically.
        </p>
      </ConfigurationExample>
    </section>
  );
}
