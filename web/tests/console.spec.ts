import { test, expect, type Page } from "@playwright/test";
import { readFileSync, statSync } from "node:fs";
import { join } from "node:path";

async function connect(page: Page) {
  await page.goto("admin/");
  await page.getByLabel("Management token").fill("management-test");
  await page.getByRole("button", { name: "Connect to gateway" }).click();
  await expect(
    page.getByRole("heading", { name: "Overview", exact: true }),
  ).toBeVisible();
}

test("installs, configures, reloads and removes a plugin through the store", async ({
  page,
  request,
}) => {
  await connect(page);
  await page.getByRole("button", { name: "Plugin Store", exact: true }).click();
  const card = page
    .locator(".plugin-card")
    .filter({
      has: page.getByRole("heading", { name: "Response headers", exact: true }),
    });
  await card.getByRole("button", { name: "Install", exact: true }).click();
  await page
    .getByLabel("Plugin configuration (JSON)")
    .fill('{"headers":{"x-browser-plugin":"configured"}}');
  await page
    .getByRole("button", { name: "Install plugin", exact: true })
    .click();
  await expect(card.getByText("active", { exact: true })).toBeVisible();
  const auth = { Authorization: "Bearer browser-generation" };
  expect(
    (await request.get("v1/models", { headers: auth })).headers()[
      "x-browser-plugin"
    ],
  ).toBe("configured");
  await card.getByRole("button", { name: "Reload", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Plugin reloaded");
  await card.getByRole("button", { name: "Disable", exact: true }).click();
  await expect(card.getByText("disabled", { exact: true })).toBeVisible();
  expect(
    (await request.get("v1/models", { headers: auth })).headers()[
      "x-browser-plugin"
    ],
  ).toBeUndefined();
  await card.getByRole("button", { name: "Enable", exact: true }).click();
  await expect(card.getByText("active", { exact: true })).toBeVisible();
  await card.getByRole("button", { name: "Configure", exact: true }).click();
  await page
    .getByLabel("Plugin configuration (JSON)")
    .fill('{"headers":{"x-browser-plugin":"updated"}}');
  await page.getByRole("button", { name: "Save plugin", exact: true }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect(
    (await request.get("v1/models", { headers: auth })).headers()[
      "x-browser-plugin"
    ],
  ).toBe("updated");
  await card
    .getByRole("button", { name: "Uninstall response-headers", exact: true })
    .click();
  await expect(card.getByText("available", { exact: true })).toBeVisible();
  expect(
    (await request.get("v1/models", { headers: auth })).headers()[
      "x-browser-plugin"
    ],
  ).toBeUndefined();
  await page
    .getByRole("button", { name: "Install from GitHub", exact: true })
    .click();
  await page
    .getByLabel("GitHub repository URL")
    .fill("https://example.test/owner/repository");
  await page.getByLabel("Branch, tag or commit").fill("v1.0.0");
  await page.getByLabel("Plugin subdirectory").fill("plugins/example");
  await page
    .getByRole("button", { name: "Install plugin", exact: true })
    .click();
  await expect(page.getByRole("dialog").getByRole("alert")).toContainText(
    "Request validation failed",
  );
  await expect(page.getByLabel("Plugin subdirectory")).toHaveValue(
    "plugins/example",
  );
  await page
    .getByRole("button", { name: "Close plugin editor", exact: true })
    .click();
});

test("rejects generation tokens and keeps admin credentials in tab memory", async ({
  page,
}) => {
  await page.goto("admin/");
  await page.getByLabel("Management token").fill("browser-generation");
  await page.getByRole("button", { name: "Connect to gateway" }).click();
  await expect(page.getByRole("alert")).toContainText(
    "management bearer token",
  );
  await connect(page);
  expect(
    await page.evaluate(() => [localStorage.length, sessionStorage.length]),
  ).toEqual([0, 0]);
  await page.getByRole("button", { name: "Disconnect", exact: true }).click();
  await expect(page.getByLabel("Management token")).toHaveValue("");
});

test("shows real gateway metrics, tasks, usage and Prometheus through the SDK", async ({
  page,
  request,
}) => {
  const create = await request.post("v1/images", {
    headers: { Authorization: "Bearer browser-generation" },
    data: { input: [{ type: "text", text: "browser integration task" }] },
  });
  expect(create.status()).toBe(202);
  const task = await create.json();
  await connect(page);
  await expect(
    page.getByText("test-provider", { exact: true }).first(),
  ).toBeVisible();
  await page.getByRole("button", { name: "Tasks", exact: true }).click();
  await expect(
    page.locator(".task-id", { hasText: task.id.slice(0, 20) }),
  ).toBeVisible();
  await page.getByLabel("Filter status").selectOption("failed");
  await expect(page.getByText("No tasks yet.", { exact: false })).toBeVisible();
  await page.getByLabel("Filter status").selectOption("succeeded");
  await expect(
    page.locator(".task-id", { hasText: task.id.slice(0, 20) }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Metrics", exact: true }).click();
  const activity = page.getByRole("region", { name: "Resource activity" });
  await expect(activity).toContainText("browser");
  await activity.getByLabel("Resource type").selectOption("model");
  await activity.getByLabel("Search activity").fill("fake-image-1");
  const model = activity.getByRole("row").filter({ hasText: "fake-image-1" });
  await expect(model).toContainText("100%");
  await expect(model).toContainText("$0.25");
  await activity.getByLabel("Resource type").selectOption("account");
  await expect(activity).toContainText("test-provider");
  await expect(activity).toContainText("default");
  await activity.getByLabel("Failures or rejections").check();
  await expect(activity).toContainText("No matching backend accounts");
  await activity.getByLabel("Failures or rejections").uncheck();
  await expect(
    page.getByText("gateway_requests_total", { exact: true }).first(),
  ).toBeVisible();
  await page.getByRole("button", { name: "Prometheus exposition" }).click();
  await expect(page.getByRole("dialog").locator("pre")).toContainText(
    "gateway_async_tasks_submitted_total",
  );
  await page.getByRole("button", { name: "Close metrics" }).click();
  await page.getByRole("button", { name: "Usage", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "browser", exact: true }),
  ).toBeVisible();
});

test("creates, configures, disables, and deletes a backend", async ({
  page,
}, testInfo) => {
  await connect(page);
  await page.getByRole("button", { name: "Backends", exact: true }).click();
  await page.getByRole("button", { name: "Add backend" }).click();
  await page
    .getByLabel("Backend name", { exact: true })
    .fill("browser-backend");
  await page.getByLabel("Provider type").selectOption("fake");
  await page
    .getByLabel("Provider API key", { exact: true })
    .fill("browser-provider-secret");
  await page
    .getByLabel("Routing tags", { exact: true })
    .fill("development, browser");
  await page.getByRole("button", { name: "Save changes" }).click();
  const card = page.locator(".resource-card").filter({
    has: page.getByRole("heading", { name: "browser-backend", exact: true }),
  });
  await expect(card).toBeVisible();
  await expect(card.getByText("active", { exact: true })).toBeVisible();
  const directory = join(
    testInfo.config.metadata.managementConfigDirectory as string,
    testInfo.project.name,
  );
  const persisted = readFileSync(join(directory, "management.json"), "utf8");
  expect(persisted).not.toContain("browser-provider-secret");
  expect(
    JSON.parse(persisted).backends.find(
      (backend: { name: string }) => backend.name === "browser-backend",
    ).api_key,
  ).toMatch(/^enc:v1:/);
  expect(statSync(join(directory, ".mm-gateway.key")).mode & 0o777).toBe(0o600);
  await card.getByRole("button", { name: "Configure" }).click();
  await expect(
    page.getByLabel("Provider API key", { exact: true }),
  ).toHaveValue("");
  await page.getByLabel("Enabled", { exact: true }).uncheck();
  await page.getByRole("button", { name: "Save changes" }).click();
  await expect(card.getByText("disabled", { exact: true })).toBeVisible();
  await card
    .getByRole("button", { name: "Delete browser-backend", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Delete resource", exact: true })
    .click();
  await expect(card).toHaveCount(0);
});

test("manages a budgeted API key without revealing its token", async ({
  page,
  request,
}) => {
  await connect(page);
  await page.getByRole("button", { name: "API keys", exact: true }).click();
  await page.getByRole("button", { name: "Add API key" }).click();
  await page.getByLabel("Key ID", { exact: true }).fill("browser-key");
  await page.getByRole("button", { name: "Generate token" }).click();
  await expect(page.getByLabel("API token", { exact: true })).toHaveValue(
    /^mm_[a-f0-9]{64}$/,
  );
  await expect(page.getByRole("button", { name: "Copy token" })).toBeVisible();
  await page
    .getByLabel("API token", { exact: true })
    .fill("browser-client-secret");
  await page.getByLabel("Total cost limit (USD)").fill("3.5");
  await page.getByLabel("Total request limit").fill("8");
  await page.getByLabel("Rate limit (requests/min)").fill("1");
  await page
    .getByLabel("Budget (JSON)", { exact: true })
    .fill('{"period":"day","limit_usd":12}');
  await page.getByRole("button", { name: "Save changes" }).click();
  const card = page.locator(".resource-card").filter({
    has: page.getByRole("heading", { name: "browser-key", exact: true }),
  });
  await expect(card).toContainText("$12.00 / day");
  await expect(card).toContainText("$0.00 / $3.50");
  await expect(card).toContainText("0 / 8");
  expect(await page.locator("body").innerText()).not.toContain(
    "browser-client-secret",
  );
  const usage = await request.get("v1/usage", {
    headers: { Authorization: "Bearer browser-client-secret" },
  });
  expect((await usage.json()).key.limit_usd).toBe(12);
  const options = {
    headers: { Authorization: "Bearer browser-client-secret" },
    data: { input: [{ type: "text", text: "quota check" }] },
  };
  expect((await request.post("v1/images", options)).status()).toBe(202);
  const limited = await request.post("v1/images", options);
  expect(limited.status()).toBe(429);
  expect((await limited.json()).code).toBe("rate_limit_exceeded");
  await page.getByRole("button", { name: "Refresh", exact: true }).click();
  await expect(card).toContainText("1 / 8");
  await expect(card).toContainText("Rate limited");
  await card
    .getByRole("button", { name: "View activity for browser-key" })
    .click();
  const activity = page.getByRole("region", { name: "Resource activity" });
  await expect(activity.getByLabel("Search activity")).toHaveValue(
    "browser-key",
  );
  await expect(activity.locator(".problem-count")).toHaveText("1");
  await page.getByRole("button", { name: "Usage", exact: true }).click();
  const panel = page
    .locator("section")
    .filter({ has: page.getByRole("heading", { name: "browser-key" }) });
  await expect(panel).toContainText("7 remaining");
  await expect(panel).toContainText("$0.25 / $3.50");
  await page.getByRole("button", { name: "API keys", exact: true }).click();
  await card.getByRole("button", { name: "Configure" }).click();
  await expect(page.getByLabel("Total request limit")).toHaveValue("8");
  await expect(page.getByLabel("API token", { exact: true })).toHaveValue("");
  await page.getByLabel("Rate limit (requests/min)").fill("");
  await page.getByRole("button", { name: "Save changes" }).click();
  await expect(card).toContainText("1 / Unlimited");
  await expect(card).not.toContainText("Rate limited");
  await card
    .getByRole("button", { name: "Delete browser-key", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Delete resource", exact: true })
    .click();
  await expect(card).toHaveCount(0);
  expect(
    (
      await request.get("v1/usage", {
        headers: { Authorization: "Bearer browser-client-secret" },
      })
    ).status(),
  ).toBe(401);
});

test.describe("API key expiry", () => {
  test.use({ timezoneId: "America/New_York" });

  test("creates, expires and renews a key in local time", async ({
    page,
    request,
  }) => {
    await connect(page);
    const keys = page.getByRole("button", { name: "API keys", exact: true });
    await keys.click();
    await page.getByRole("button", { name: "Add API key" }).click();
    await page.getByLabel("Key ID", { exact: true }).fill("temporary");
    await page.getByLabel("API token", { exact: true }).fill("temporary-token");
    const expiry = page.getByLabel("Expiry time", { exact: true });
    const save = page.getByRole("button", { name: "Save changes" });
    await expect(expiry).toHaveValue("");
    await expect(page.getByText(/America\/New_York/)).toBeVisible();
    await expiry.fill("2027-03-14T02:30");
    await save.click();
    await expect(expiry).toHaveJSProperty(
      "validationMessage",
      "Choose a valid local date and time.",
    );
    await expiry.fill("2099-07-08T13:42:15");
    await save.click();
    const card = page
      .locator(".resource-card")
      .filter({ hasText: "temporary" });
    const edit = card.getByRole("button", { name: "Configure" });
    await expect(card.locator(".badge")).toHaveText("active");
    await expect(card.locator("time")).toHaveAttribute(
      "datetime",
      "2099-07-08T17:42:15Z",
    );
    const headers = { Authorization: "Bearer temporary-token" };
    const usage = () => request.get("v1/usage", { headers });
    expect((await (await usage()).json()).expires_at).toBe(
      "2099-07-08T17:42:15Z",
    );
    await edit.click();
    await expect(expiry).toHaveValue("2099-07-08T13:42:15");
    await expiry.fill("2001-01-01T08:30");
    await expect(page.getByText(/This time has passed/)).toBeVisible();
    await save.click();
    await expect(card.locator(".badge")).toHaveText("expired");
    const denied = await usage();
    expect(denied.status()).toBe(401);
    expect((await denied.json()).code).toBe("api_key_expired");
    await page.getByRole("button", { name: "Usage", exact: true }).click();
    const panel = page
      .locator("section")
      .filter({ has: page.getByRole("heading", { name: "temporary" }) });
    await expect(panel.locator(".badge")).toHaveText("expired");
    await keys.click();
    await edit.click();
    await page.getByRole("button", { name: "Clear expiry" }).click();
    await expect(expiry).toHaveValue("");
    await save.click();
    await expect(card.locator(".badge")).toHaveText("active");
    await expect(card.locator("time")).toHaveCount(0);
    expect((await usage()).status()).toBe(200);
    await card.getByRole("button", { name: "Delete temporary" }).click();
    await page
      .getByRole("button", { name: "Delete resource", exact: true })
      .click();
    await expect(card).toHaveCount(0);
  });
});

test("manages proxy pools and applies routing policy", async ({
  page,
  request,
}) => {
  await connect(page);
  await page.getByRole("button", { name: "Proxies", exact: true }).click();
  await page.getByRole("button", { name: "Add proxy" }).click();
  await page
    .getByLabel("Upstream base URL", { exact: true })
    .fill("https://browser.example.test/v1");
  await page
    .getByLabel("Account pool (JSON)", { exact: true })
    .fill('[{"id":"primary","headers":{"X-API-Key":"private-proxy-key"}}]');
  await page.getByRole("button", { name: "Save changes" }).click();
  const card = page.locator(".resource-card").filter({
    has: page.getByRole("heading", {
      name: "browser.example.test",
      exact: true,
    }),
  });
  await expect(card).toContainText("active");
  await card
    .getByRole("button", { name: "Delete browser.example.test", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Delete resource", exact: true })
    .click();
  await expect(card).toHaveCount(0);
  await page.getByRole("button", { name: "Routing", exact: true }).click();
  await page.getByRole("radio", { name: "Cost", exact: true }).check();
  await page
    .getByLabel("Routing profiles (JSON)", { exact: true })
    .fill('{"fast":{"optimize":"latency","tags":["test"]}}');
  await page.getByRole("button", { name: "Save routing", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Changes applied");
  const response = await request.get("v1/management/config", {
    headers: { Authorization: "Bearer management-test" },
  });
  const config = (await response.json()).config;
  expect(config.routing_default_optimize).toBe("cost");
  expect(config.routing_profiles.fast.optimize).toBe("latency");
});

test("shows a revision conflict and lets the operator reload", async ({
  page,
  request,
}) => {
  await connect(page);
  await page.getByRole("button", { name: "API keys", exact: true }).click();
  const admin = { Authorization: "Bearer management-test" };
  const old = await request.get("v1/management/config", {
    headers: admin,
  });
  await request.put("v1/management/config", {
    headers: { ...admin, "If-Match": old.headers().etag },
    data: (await old.json()).config,
  });
  await page.getByRole("button", { name: "Add API key" }).click();
  await page.getByLabel("Key ID", { exact: true }).fill("conflict-key");
  await page.getByLabel("API token", { exact: true }).fill("conflict-token");
  await page.getByRole("button", { name: "Save changes" }).click();
  await expect(page.getByRole("dialog").getByRole("alert")).toContainText(
    "Configuration changed",
  );
  await page.getByRole("button", { name: "Close editor" }).click();
  await page.getByRole("button", { name: "Reload configuration" }).click();
  await expect(page.getByRole("status")).toContainText(
    "Configuration reloaded",
  );
});

test("selects built-in, discovered and manual models and routes aliases", async ({
  page,
  request,
}) => {
  await connect(page);
  await page.getByRole("button", { name: "Backends", exact: true }).click();
  await page.getByRole("button", { name: "Add backend" }).click();
  await page.getByLabel("Backend name", { exact: true }).fill("model-controls");
  await page.getByLabel("Provider type").selectOption("fake");
  await page
    .getByLabel("Provider API key", { exact: true })
    .fill("browser-model-secret");
  await page
    .getByLabel("Base URL", { exact: true })
    .fill("http://127.0.0.1:8765/browser-upstream/v1");
  await expect(
    page.getByText("Backend setup example", { exact: true }),
  ).toBeVisible();
  await page.getByLabel("Use provider defaults", { exact: true }).uncheck();
  await expect(page.locator(".model-options input:checked")).toHaveCount(0);
  await expect(
    page.getByText("No models are active.", { exact: false }),
  ).toBeVisible();
  await page.getByLabel("Activate image model fake-image-1").check();
  await page.getByRole("button", { name: "List models from backend" }).click();
  await expect(
    page.getByText("2 models returned by the upstream."),
  ).toBeVisible();
  await page
    .getByLabel("Activate discovered image model upstream-image-next", {
      exact: true,
    })
    .check();
  await page
    .getByLabel("Manual model ID", { exact: true })
    .fill("manual-image-next");
  await page.getByRole("button", { name: "Add model", exact: true }).click();
  await page.getByLabel("Model alias", { exact: true }).fill("browser-stable");
  await page
    .getByLabel("Alias target model", { exact: true })
    .selectOption("manual-image-next");
  await page.getByRole("button", { name: "Add alias", exact: true }).click();
  await expect(
    page.getByText("Model selection & alias example", { exact: true }),
  ).toBeVisible();
  await page
    .getByRole("heading", { name: "Active models", exact: true })
    .scrollIntoViewIfNeeded();
  await page.screenshot({ path: "test-results/backend-models-desktop.png" });
  await page.setViewportSize({ width: 390, height: 844 });
  await page
    .getByLabel("Target for alias browser-stable", { exact: true })
    .scrollIntoViewIfNeeded();
  expect(
    await page
      .getByRole("dialog")
      .evaluate((element) => element.scrollWidth <= element.clientWidth),
  ).toBe(true);
  await page.screenshot({ path: "test-results/backend-models-mobile.png" });
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.getByRole("button", { name: "Save changes", exact: true }).click();
  const card = page.locator(".resource-card").filter({
    has: page.getByRole("heading", { name: "model-controls", exact: true }),
  });
  await expect(card).toContainText("Active models 3");
  await expect(card).toContainText("1 alias");
  const admin = { Authorization: "Bearer management-test" };
  const loaded = await request.get("v1/management/config", { headers: admin });
  const backend = (await loaded.json()).config.backends.find(
    (item: { name: string }) => item.name === "model-controls",
  );
  expect(backend.models).toEqual({
    image: ["fake-image-1", "upstream-image-next", "manual-image-next"],
    video: [],
    music: [],
  });
  expect(backend.model_aliases).toEqual({
    "browser-stable": "manual-image-next",
  });
  const submitted = await request.post("v1/images", {
    headers: { Authorization: "Bearer browser-generation" },
    data: {
      model: "browser-stable",
      input: [{ type: "text", text: "alias integration" }],
    },
  });
  expect(submitted.status()).toBe(202);
  const task = await submitted.json();
  const tasks = await request.get("v1/management/tasks", {
    headers: admin,
    params: { backend: "model-controls" },
  });
  expect(
    (await tasks.json()).data.find(
      (item: { id: string }) => item.id === task.id,
    ).model,
  ).toBe("browser-stable");
  await card.getByRole("button", { name: "Configure" }).click();
  await expect(
    page.getByLabel("Activate image model manual-image-next", { exact: true }),
  ).toBeChecked();
  await expect(page.getByText("browser-stable", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "List models from backend" }).click();
  await expect(
    page.getByText("2 models returned by the upstream."),
  ).toBeVisible();
  await page
    .getByLabel("Target for alias browser-stable", { exact: true })
    .selectOption("upstream-image-next");
  await page.getByRole("button", { name: "Save changes", exact: true }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  const updated = await request.get("v1/management/config", { headers: admin });
  expect(
    (await updated.json()).config.backends.find(
      (item: { name: string }) => item.name === "model-controls",
    ).model_aliases,
  ).toEqual({ "browser-stable": "upstream-image-next" });
  await card.getByRole("button", { name: "Configure" }).click();
  await page.getByLabel("Use provider defaults", { exact: true }).check();
  await page
    .getByRole("button", { name: "Remove alias browser-stable", exact: true })
    .click();
  await page.getByRole("button", { name: "Save changes", exact: true }).click();
  await card
    .getByRole("button", { name: "Delete model-controls", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Delete resource", exact: true })
    .click();
  await expect(card).toHaveCount(0);
});

test("provider defaults select and clear all built-ins, including voice design", async ({
  page,
  request,
}) => {
  await connect(page);
  await page.getByRole("button", { name: "Backends", exact: true }).click();
  await page.getByRole("button", { name: "Add backend" }).click();
  await page.getByLabel("Backend name", { exact: true }).fill("voice-picker");
  await page.getByLabel("Provider API key", { exact: true }).fill("test-key");
  const provider = page.getByLabel("Provider type");
  const audio = page.getByRole("group", { name: "Audio models", exact: true });
  const designs = audio.getByRole("group", { name: "Voice design models" });
  const defaults = page.getByLabel("Use provider defaults");
  const speech = audio.getByLabel("Activate audio model eleven_v3", {
    exact: true,
  });
  const v3 = designs.getByLabel("Activate voice design model eleven_ttv_v3");
  const v2 = designs.getByLabel(
    "Activate voice design model eleven_multilingual_ttv_v2",
  );

  await provider.selectOption("elevenlabs");
  await expect(v2).toBeChecked();
  await expect(v3).toBeChecked();
  await expect(defaults).toBeChecked();
  await expect(page.locator(".model-options input:not(:checked)")).toHaveCount(
    0,
  );
  await v3.uncheck();
  await expect(defaults).not.toBeChecked();
  await expect(v2).toBeChecked();
  await expect(speech).toBeChecked();
  await v3.check();
  await expect(v2).toBeChecked();
  await speech.uncheck();
  await expect(v3).toBeChecked();

  await defaults.check();
  await expect(speech).toBeChecked();
  await expect(page.locator(".model-options input:not(:checked)")).toHaveCount(
    0,
  );
  await defaults.uncheck();
  await expect(page.locator(".model-options input:checked")).toHaveCount(0);
  await expect(designs.getByRole("checkbox")).toHaveCount(2);
  await speech.check();
  await expect(v2).not.toBeChecked();
  await expect(v3).not.toBeChecked();
  await v3.check();
  await v2.check();
  await expect(page.locator(".model-options input:checked")).toHaveCount(3);
  await expect(
    page.getByLabel("Alias target model").locator("option"),
  ).toHaveText(["eleven_v3"]);

  const save = page.getByRole("button", { name: "Save changes", exact: true });
  await save.click();
  const card = page.locator(".resource-card").filter({
    has: page.getByRole("heading", { name: "voice-picker", exact: true }),
  });
  await expect(card).toContainText("Active models 3");
  const savedBackend = async () => {
    const response = await request.get("v1/management/config", {
      headers: { Authorization: "Bearer management-test" },
    });
    return (await response.json()).config.backends.find(
      (item: { name: string }) => item.name === "voice-picker",
    );
  };
  expect((await savedBackend()).models).toEqual({
    audio: ["eleven_v3"],
    voice_design: ["eleven_ttv_v3", "eleven_multilingual_ttv_v2"],
    music: [],
    transcription: [],
  });
  await card.getByRole("button", { name: "Configure" }).click();
  await expect(v2).toBeChecked();
  await expect(v3).toBeChecked();
  await v2.uncheck();
  await v3.uncheck();
  await expect(speech).toBeChecked();
  await save.click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect((await savedBackend()).models.voice_design).toEqual([]);
  await expect(card).toContainText("Active models 1");
  await card.getByRole("button", { name: "Configure" }).click();
  await expect(v2).not.toBeChecked();
  await defaults.check();
  await expect(v2).toBeChecked();
  await expect(v3).toBeChecked();
  await save.click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect((await savedBackend()).models).toBeNull();
  await card.getByRole("button", { name: "Delete voice-picker" }).click();
  await page.getByRole("button", { name: "Delete resource" }).click();
  await expect(card).toHaveCount(0);
});

test("a MiniMax design-only backend serves an existing generation key", async ({
  page,
  request,
}) => {
  await connect(page);
  const headers = { Authorization: "Bearer browser-generation" };
  const models = async () =>
    (await (await request.get("v1/models?modality=audio", { headers })).json())
      .data;
  const design = "minimax-voice-design";
  const entry = { id: design, object: "model", modality: "audio" };
  expect(await models()).not.toContainEqual(entry);
  await page.getByRole("button", { name: "Backends", exact: true }).click();
  await page.getByRole("button", { name: "Add backend" }).click();
  await page.getByLabel("Backend name", { exact: true }).fill("design-only");
  await page.getByLabel("Provider API key", { exact: true }).fill("test-key");
  await page.getByLabel("Provider type").selectOption("minimax");
  const choice = page.getByLabel(`Activate voice design model ${design}`);
  await expect(choice).toBeChecked();
  await page.getByLabel("Use provider defaults").uncheck();
  await choice.check();
  await expect(page.locator(".model-options input:checked")).toHaveCount(1);
  await page.getByRole("button", { name: "Save changes", exact: true }).click();
  const card = page.locator(".resource-card").filter({
    has: page.getByRole("heading", { name: "design-only", exact: true }),
  });
  await expect(card).toContainText("Active models 1");
  expect(await models()).toContainEqual(entry);
  await card.getByRole("button", { name: "Configure" }).click();
  await expect(choice).toBeChecked();
  await expect(page.locator(".model-options input:checked")).toHaveCount(1);
  await choice.uncheck();
  await page.getByRole("button", { name: "Save changes", exact: true }).click();
  await expect(card).toContainText("Active models 0");
  expect(await models()).not.toContainEqual(entry);
  await card.getByRole("button", { name: "Delete design-only" }).click();
  await page.getByRole("button", { name: "Delete resource" }).click();
  await expect(card).toHaveCount(0);
});

test("voice design handles legacy pins, manual IDs and provider changes", async ({
  page,
}) => {
  await connect(page);
  await page.getByRole("button", { name: "Backends", exact: true }).click();
  await page.getByRole("button", { name: "Add backend" }).click();
  const provider = page.getByLabel("Provider type");
  const options = page.getByLabel("Provider options (JSON)");
  const designs = page.getByRole("group", { name: "Voice design models" });
  const defaults = page.getByLabel("Use provider defaults");
  await expect(
    page.getByLabel("Activate audio model tts-1", { exact: true }),
  ).toBeVisible();
  await expect(designs).toHaveCount(0);
  await provider.selectOption("minimax");
  const builtin = designs.getByLabel(
    "Activate voice design model minimax-voice-design",
  );
  await expect(builtin).toBeChecked();
  await options.fill('{"transcription_only":true}');
  await expect(designs).toHaveCount(0);
  await options.fill('{"audio_only":true,"voice_design_model":"old-pin"}');
  await expect(
    designs.getByLabel("Activate voice design model old-pin"),
  ).toBeChecked();
  await expect(builtin).not.toBeChecked();
  await defaults.check();
  await expect(builtin).toBeChecked();
  expect(JSON.parse(await options.inputValue())).toEqual({ audio_only: true });
  await defaults.uncheck();
  await page.getByLabel("Model modality").selectOption("voice_design");
  await page.getByLabel("Manual model ID").fill("new-design");
  await page.getByRole("button", { name: "Add model", exact: true }).click();
  await expect(
    designs.getByLabel("Activate voice design model new-design"),
  ).toBeChecked();
  await expect(builtin).not.toBeChecked();
  await provider.selectOption("fish");
  await expect(
    designs.getByLabel("Activate voice design model voice-design-1"),
  ).toBeChecked();
  await expect(designs).not.toContainText("new-design");
  await expect(defaults).toBeChecked();
});

test("shows actionable configuration examples and supports manual models after discovery failure", async ({
  page,
}) => {
  await connect(page);
  await page.getByRole("button", { name: "Backends", exact: true }).click();
  await page.getByRole("button", { name: "Add backend" }).click();
  await page.getByLabel("Backend name", { exact: true }).fill("manual-only");
  await page.getByLabel("Provider type").selectOption("fake");
  await page
    .getByLabel("Provider API key", { exact: true })
    .fill("manual-secret");
  await page.getByRole("button", { name: "List models from backend" }).click();
  await expect(page.getByRole("dialog").getByRole("alert")).toContainText(
    "no default model-list API",
  );
  await page
    .getByLabel("Manual model ID", { exact: true })
    .fill("future-manual-only");
  await page.getByRole("button", { name: "Add model", exact: true }).click();
  await expect(
    page.getByLabel("Activate image model future-manual-only", { exact: true }),
  ).toBeChecked();
  await page.getByRole("button", { name: "Close editor" }).click();
  await page.getByRole("button", { name: "API keys", exact: true }).click();
  await page.getByRole("button", { name: "Add API key" }).click();
  await expect(
    page.getByText("API key permissions & budget example", { exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Close editor" }).click();
  await page.getByRole("button", { name: "Proxies", exact: true }).click();
  await page.getByRole("button", { name: "Add proxy" }).click();
  await expect(
    page.getByText("Proxy account pool example", { exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Close editor" }).click();
  await page.getByRole("button", { name: "Routing", exact: true }).click();
  await expect(
    page.getByText("Routing profile & request example", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Model catalog override example", { exact: true }),
  ).toBeVisible();
});

test("renders a usable dashboard on desktop and mobile", async ({ page }) => {
  await connect(page);
  await page.screenshot({
    path: "test-results/overview-desktop.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(
    page.getByRole("heading", { name: "Overview", exact: true }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "test-results/overview-mobile.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "API keys", exact: true }).click();
  await page.getByRole("button", { name: "Add API key" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(page.getByLabel("Total request limit")).toBeVisible();
  expect(
    await page
      .locator(".editor-body")
      .evaluate((el) => el.scrollWidth <= el.clientWidth),
  ).toBe(true);
  await page.getByRole("button", { name: "Close editor" }).click();
  await page.getByRole("button", { name: "Metrics", exact: true }).click();
  await expect(page.getByLabel("Resource type")).toBeVisible();
  expect(
    await page
      .locator(".activity-panel .table-wrap")
      .evaluate((el) => el.scrollWidth <= el.clientWidth),
  ).toBe(true);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
});
