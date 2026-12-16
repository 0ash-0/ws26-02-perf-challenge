(() => {
  "use strict";

  const REPO_URL = "https://github.com/hkust-asc/ws26-02-perf-challenge";
  const HANDLE_PATTERN = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/;
  const SHA_PATTERN = /^(?:[0-9a-f]{40}|[0-9a-f]{64})$/i;
  const MILLISECONDS = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  });
  const HKT_PARTS = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Hong_Kong",
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23"
  });

  const state = {
    entries: [],
    view: [],
    updated: null,
    excluded: 0,
    loading: true,
    error: null,
    filters: {
      query: "",
      stack: "all",
      device: "all"
    }
  };

  const elements = {};

  function cacheElements() {
    elements.body = document.getElementById("leaderboard-body");
    elements.tableWrap = document.getElementById("table-wrap");
    elements.empty = document.getElementById("ledger-empty");
    elements.noMatch = document.getElementById("ledger-nomatch");
    elements.error = document.getElementById("ledger-error");
    elements.errorDetail = document.getElementById("error-detail");
    elements.status = document.getElementById("ledger-status");
    elements.updated = document.getElementById("updated-status");
    elements.note = document.getElementById("ledger-note");
    elements.handleFilter = document.getElementById("handle-filter");
    elements.stackFilter = document.getElementById("stack-filter");
    elements.deviceButtons = Array.from(document.querySelectorAll(".device-button"));
    elements.resetFilters = document.getElementById("reset-filters");
    elements.clearNoMatch = document.getElementById("clear-nomatch");
  }

  function bindEvents() {
    elements.handleFilter.addEventListener("input", () => {
      state.filters.query = elements.handleFilter.value.trim().toLowerCase();
      applyFilters();
    });

    elements.handleFilter.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && elements.handleFilter.value) {
        elements.handleFilter.value = "";
        state.filters.query = "";
        applyFilters();
      }
    });

    elements.stackFilter.addEventListener("change", () => {
      state.filters.stack = elements.stackFilter.value;
      applyFilters();
    });

    elements.deviceButtons.forEach((button) => {
      button.addEventListener("click", () => {
        setDeviceFilter(button.dataset.device);
      });
    });

    elements.resetFilters.addEventListener("click", () => {
      resetFilters();
      elements.handleFilter.focus();
    });

    elements.clearNoMatch.addEventListener("click", () => {
      resetFilters();
      elements.handleFilter.focus();
    });
  }

  async function init() {
    cacheElements();
    bindEvents();
    setLoadingState();

    try {
      const response = await fetch(new URL("leaderboard.json", window.location.href), {
        cache: "no-store"
      });

      if (!response.ok) {
        throw createLoadError(`Leaderboard request failed with HTTP ${response.status}.`, "network");
      }

      let payload;
      try {
        payload = await response.json();
      } catch (error) {
        throw createLoadError("leaderboard.json is not valid JSON.", "schema");
      }

      const normalized = normalizePayload(payload);
      state.entries = normalized.entries;
      state.updated = normalized.updated;
      state.excluded = normalized.excluded;
      state.loading = false;
      state.error = null;

      populateStackFilter();
      applyFilters();
    } catch (error) {
      renderError(error);
    }
  }

  function createLoadError(message, code) {
    const error = new Error(message);
    error.code = code;
    return error;
  }

  function normalizePayload(payload) {
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
      throw createLoadError("The leaderboard root must be a JSON object.", "schema");
    }

    if (!Object.prototype.hasOwnProperty.call(payload, "entries") || !Array.isArray(payload.entries)) {
      throw createLoadError("leaderboard.json must include an entries array.", "schema");
    }

    let updated = null;
    if (payload.updated !== null && payload.updated !== undefined) {
      if (typeof payload.updated !== "string" || Number.isNaN(Date.parse(payload.updated))) {
        throw createLoadError("updated must be null or an ISO timestamp.", "schema");
      }
      updated = new Date(payload.updated);
    }

    let excluded = 0;
    const entries = [];

    payload.entries.forEach((rawEntry) => {
      const entry = normalizeEntry(rawEntry);
      if (entry) {
        entries.push(entry);
      } else {
        excluded += 1;
      }
    });

    entries.sort((left, right) => {
      if (left.ms !== right.ms) {
        return left.ms - right.ms;
      }
      const handleOrder = left.handle.localeCompare(right.handle, "en", { sensitivity: "base" });
      if (handleOrder !== 0) {
        return handleOrder;
      }
      return left.pr - right.pr;
    });

    let currentRank = 0;
    let previousMs = null;
    const rankedEntries = entries.map((entry, index) => {
      if (index === 0 || entry.ms !== previousMs) {
        currentRank = index + 1;
        previousMs = entry.ms;
      }
      return { ...entry, rank: currentRank };
    });

    return { updated, entries: rankedEntries, excluded };
  }

  function normalizeEntry(rawEntry) {
    if (!rawEntry || typeof rawEntry !== "object" || Array.isArray(rawEntry)) {
      return null;
    }

    if (typeof rawEntry.handle !== "string") {
      return null;
    }
    const handle = rawEntry.handle.trim();
    if (!HANDLE_PATTERN.test(handle) || handle.includes("--")) {
      return null;
    }

    if (typeof rawEntry.stack !== "string") {
      return null;
    }
    const stack = rawEntry.stack.trim();
    if (!stack || stack.length > 40) {
      return null;
    }

    if (typeof rawEntry.device !== "string") {
      return null;
    }
    const device = rawEntry.device.trim().toUpperCase();
    if (device !== "CPU" && device !== "GPU") {
      return null;
    }

    if (typeof rawEntry.ms !== "number" || !Number.isFinite(rawEntry.ms) || rawEntry.ms <= 0) {
      return null;
    }

    if (!Number.isInteger(rawEntry.pr) || rawEntry.pr < 1) {
      return null;
    }

    if (typeof rawEntry.sha !== "string") {
      return null;
    }
    const sha = rawEntry.sha.trim().toLowerCase();
    if (!SHA_PATTERN.test(sha)) {
      return null;
    }

    return {
      handle,
      stack,
      device,
      ms: rawEntry.ms,
      pr: rawEntry.pr,
      sha
    };
  }

  function populateStackFilter() {
    const stackMap = new Map();
    state.entries.forEach((entry) => {
      const key = entry.stack.toLowerCase();
      if (!stackMap.has(key)) {
        stackMap.set(key, entry.stack);
      }
    });

    const options = Array.from(stackMap.entries()).sort((left, right) =>
      left[1].localeCompare(right[1], "en", { sensitivity: "base" })
    );

    elements.stackFilter.replaceChildren();
    const allOption = document.createElement("option");
    allOption.value = "all";
    allOption.textContent = "All stacks";
    elements.stackFilter.append(allOption);

    options.forEach(([value, label]) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      elements.stackFilter.append(option);
    });

    if (state.filters.stack !== "all" && !stackMap.has(state.filters.stack)) {
      state.filters.stack = "all";
    }
    elements.stackFilter.value = state.filters.stack;
  }

  function setDeviceFilter(device) {
    state.filters.device = device;
    elements.deviceButtons.forEach((button) => {
      const isActive = button.dataset.device === device;
      button.classList.toggle("is-active", isActive);
      button.setAttribute("aria-pressed", String(isActive));
    });
    applyFilters();
  }

  function resetFilters() {
    state.filters.query = "";
    state.filters.stack = "all";
    state.filters.device = "all";
    elements.handleFilter.value = "";
    elements.stackFilter.value = "all";
    elements.deviceButtons.forEach((button) => {
      const isActive = button.dataset.device === "all";
      button.classList.toggle("is-active", isActive);
      button.setAttribute("aria-pressed", String(isActive));
    });
    applyFilters();
  }

  function hasActiveFilters() {
    return (
      state.filters.query !== "" ||
      state.filters.stack !== "all" ||
      state.filters.device !== "all"
    );
  }

  function applyFilters() {
    elements.resetFilters.disabled = !hasActiveFilters();

    if (state.loading || state.error) {
      return;
    }

    const { query, stack, device } = state.filters;
    state.view = state.entries.filter((entry) => {
      if (device !== "all" && entry.device !== device) {
        return false;
      }
      if (stack !== "all" && entry.stack.toLowerCase() !== stack) {
        return false;
      }
      if (query && !entry.handle.toLowerCase().includes(query)) {
        return false;
      }
      return true;
    });

    renderUpdatedStatus();
    renderDataNote();

    if (state.entries.length === 0) {
      renderEmptyState();
      return;
    }

    if (state.view.length === 0) {
      renderNoMatchState();
      return;
    }

    renderRows(state.view);
  }

  function renderRows(entries) {
    elements.tableWrap.hidden = false;
    elements.empty.hidden = true;
    elements.noMatch.hidden = true;
    elements.error.hidden = true;

    const fragment = document.createDocumentFragment();
    entries.forEach((entry) => {
      const row = document.createElement("tr");
      if (entry.rank <= 3) {
        row.classList.add("is-podium");
      }

      const rankCell = document.createElement("td");
      rankCell.className = "rank-cell";
      rankCell.dataset.label = "Pos.";
      const rankMark = document.createElement("span");
      rankMark.className = "rank-mark";
      rankMark.textContent = String(entry.rank).padStart(2, "0");
      rankCell.append(rankMark);

      const handleCell = document.createElement("td");
      handleCell.className = "handle-cell";
      handleCell.dataset.label = "Handle";
      const handleLink = document.createElement("a");
      handleLink.className = "handle-link";
      handleLink.href = `https://github.com/${encodeURIComponent(entry.handle)}`;
      handleLink.target = "_blank";
      handleLink.rel = "noopener noreferrer";
      handleLink.textContent = entry.handle;
      handleLink.setAttribute("aria-label", `${entry.handle} on GitHub`);
      handleCell.append(handleLink);

      const stackCell = document.createElement("td");
      stackCell.dataset.label = "Stack";
      const stackChip = document.createElement("span");
      stackChip.className = "stack-chip";
      stackChip.textContent = entry.stack;
      stackCell.append(stackChip);

      const deviceCell = document.createElement("td");
      deviceCell.dataset.label = "Device";
      const deviceChip = document.createElement("span");
      deviceChip.className = `device-chip ${entry.device === "GPU" ? "device-gpu" : "device-cpu"}`;
      deviceChip.textContent = entry.device;
      deviceCell.append(deviceChip);

      const medianCell = document.createElement("td");
      medianCell.className = "ms-cell";
      medianCell.dataset.label = "Median";
      const medianValue = document.createElement("span");
      medianValue.className = "ms-value";
      medianValue.textContent = MILLISECONDS.format(entry.ms);
      const medianUnit = document.createElement("span");
      medianUnit.className = "ms-unit";
      medianUnit.textContent = "ms";
      medianCell.append(medianValue, medianUnit);

      const prCell = document.createElement("td");
      prCell.dataset.label = "PR";
      const prLink = document.createElement("a");
      prLink.className = "pr-link";
      prLink.href = `${REPO_URL}/pull/${entry.pr}`;
      prLink.target = "_blank";
      prLink.rel = "noopener noreferrer";
      prLink.textContent = `#${entry.pr}`;
      prLink.setAttribute("aria-label", `Pull request ${entry.pr}`);
      prCell.append(prLink);

      const commitCell = document.createElement("td");
      commitCell.dataset.label = "Commit";
      const commitLink = document.createElement("a");
      commitLink.className = "commit-link";
      commitLink.href = `${REPO_URL}/commit/${entry.sha}`;
      commitLink.target = "_blank";
      commitLink.rel = "noopener noreferrer";
      commitLink.textContent = entry.sha.slice(0, 7);
      commitLink.title = entry.sha;
      commitLink.setAttribute("aria-label", `Commit ${entry.sha}`);
      commitCell.append(commitLink);

      row.append(rankCell, handleCell, stackCell, deviceCell, medianCell, prCell, commitCell);
      fragment.append(row);
    });

    elements.body.replaceChildren(fragment);
    updateLedgerStatus(entries.length);
  }

  function renderEmptyState() {
    elements.tableWrap.hidden = true;
    elements.empty.hidden = false;
    elements.noMatch.hidden = true;
    elements.error.hidden = true;
    elements.status.textContent = "0 qualified runs";
  }

  function renderNoMatchState() {
    elements.tableWrap.hidden = true;
    elements.empty.hidden = true;
    elements.noMatch.hidden = false;
    elements.error.hidden = true;
    elements.status.textContent = `0 of ${state.entries.length} qualified runs match`;
  }

  function updateLedgerStatus(visibleCount) {
    const total = state.entries.length;
    const totalLabel = pluralize(total, "qualified run");
    if (visibleCount === total && !hasActiveFilters()) {
      elements.status.textContent = totalLabel;
      return;
    }
    elements.status.textContent = `${visibleCount} of ${totalLabel} shown`;
  }

  function pluralize(count, singular) {
    return `${count} ${singular}${count === 1 ? "" : "s"}`;
  }

  function renderUpdatedStatus() {
    if (!state.updated) {
      elements.updated.textContent =
        state.entries.length > 0 ? "Update time not published" : "Awaiting first qualifying run";
      return;
    }

    const parts = {};
    HKT_PARTS.formatToParts(state.updated).forEach((part) => {
      parts[part.type] = part.value;
    });
    elements.updated.textContent = `Updated ${parts.day} ${parts.month} ${parts.year} · ${parts.hour}:${parts.minute} HKT`;
  }

  function renderDataNote() {
    const baseNote = "Ranks are global. Filtering narrows the view without re-ranking entries.";
    if (state.excluded > 0) {
      const excludedNote = `${pluralize(state.excluded, "malformed entry")} omitted from the ledger.`;
      elements.note.textContent = `${excludedNote} ${baseNote}`;
      return;
    }
    elements.note.textContent = baseNote;
  }

  function setLoadingState() {
    elements.tableWrap.hidden = true;
    elements.empty.hidden = true;
    elements.noMatch.hidden = true;
    elements.error.hidden = true;
    elements.status.textContent = "Loading qualified entries…";
    elements.updated.textContent = "Awaiting leaderboard data";
    elements.resetFilters.disabled = true;
    elements.note.textContent = "Ranks are global. Filtering narrows the view without re-ranking entries.";
  }

  function renderError(error) {
    state.loading = false;
    state.error = error;
    elements.tableWrap.hidden = true;
    elements.empty.hidden = true;
    elements.noMatch.hidden = true;
    elements.error.hidden = false;
    elements.status.textContent = "Ledger unavailable";
    elements.updated.textContent = "No data loaded";
    elements.resetFilters.disabled = true;
    elements.note.textContent = "No entries are shown until leaderboard.json loads successfully.";
    elements.errorDetail.textContent =
      error && error.code === "schema"
        ? "The data file does not match the published leaderboard schema."
        : "Check that leaderboard.json is present and reachable.";
    console.error("Operation LegacyFlow leaderboard error:", error);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
