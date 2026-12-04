"use strict";

const byId = (id) => document.getElementById(id);
const currency = new Intl.NumberFormat("en-PH", { style: "currency", currency: "PHP" });
const money = (centavos) => currency.format(centavos / 100);
const kilometers = new Intl.NumberFormat("en-PH", { maximumFractionDigits: 2 });
const bayanStops = [
  { name: "Bayan terminal", tenths: 0 },
  { name: "Sample stop 2", tenths: 14 },
  { name: "Sample stop 3", tenths: 29 },
  { name: "Sample stop 4", tenths: 42 },
  { name: "Sample stop 5", tenths: 56 },
  { name: "Sample stop 6", tenths: 69 },
  { name: "LPU-C gate", tenths: 80 }
];

// The landmark table uses tenths of a kilometer along the Lancaster–Monterey
// corridor. Petron has a separate distance from Lancaster. Fares are in centavos.
const lancaster = { name: "Lancaster", tenths: 0, fareFromMonterey: 2000 };
const monterey = { name: "Monterey", tenths: 96, fare: 2000 };
const petron = { name: "Petron", tenthsFromLancaster: 86, fare: 2000 };
const generalTriasStops = [
  lancaster,
  { name: "Pascam / Kanal Road", tenths: 17, fare: 1300, fareFromMonterey: 1800 },
  { name: "Santiago", tenths: 32, fare: 1300, fareFromMonterey: 1800 },
  { name: "Bella Vista", tenths: 43, fare: 1500, fareFromMonterey: 1500 },
  { name: "Vista Mall Gen Tri", tenths: 57, fare: 1500, fareFromMonterey: 1500 },
  { name: "Tierra / Sunnybrooke", tenths: 68, fare: 1500, fareFromMonterey: 1500 },
  { name: "Country Meadow", tenths: 80, fare: 1800, fareFromMonterey: 1300 },
  { name: "Pabahay", tenths: 85, fare: 1800, fareFromMonterey: 1000 },
  monterey,
  petron
];
const montereyDropoffs = generalTriasStops.filter((stop) => stop !== monterey && stop !== petron).reverse();

const form = byId("fare-form");
const distance = byId("distance");
const route = byId("demo-route");
const pickup = byId("pickup");
const dropoff = byId("dropoff");
const quote = byId("quote");
const comparison = byId("comparison");
let demoMode = false;

function fillStops(select, stops, options = stops) {
  select.replaceChildren();
  for (const stop of options) {
    select.add(new Option(stop.name, stops.indexOf(stop)));
  }
}

function setDropoffs() {
  if (route.value === "general-trias") {
    const from = generalTriasStops[Number(pickup.value)];
    if (from === lancaster) {
      fillStops(dropoff, generalTriasStops, generalTriasStops.slice(1));
      dropoff.selectedIndex = dropoff.options.length - 1;
      return;
    }
    if (from === monterey) {
      fillStops(dropoff, generalTriasStops, [...montereyDropoffs, petron]);
      return;
    }
    const options = from === petron ? [monterey] : generalTriasStops.filter((stop) => stop !== from);
    fillStops(dropoff, generalTriasStops, options);
    return;
  }
  fillStops(dropoff, bayanStops);
  dropoff.selectedIndex = dropoff.options.length - 1;
}

function setRoute() {
  const generalTrias = route.value === "general-trias";
  fillStops(pickup, generalTrias ? generalTriasStops : bayanStops);
  setDropoffs();
  byId("route-hint").textContent = generalTrias
    ? "Choose your pickup and drop-off. Some trips have incomplete fare or distance data."
    : "Bayan–LPU-C sample stops and distances are simulated.";
  updateFareMode();
}

function updateFareMode() {
  const listedFare = demoMode && route.value === "general-trias";
  byId("passenger-fare").hidden = listedFare;
  byId("minimum-fare").hidden = listedFare;
  byId("result-heading").textContent = listedFare ? "Listed fare" : "Fare estimate";
  byId("result-hint").textContent = listedFare
    ? "Check the fare listed for your chosen stops."
    : "Check your fare to see the estimated price per passenger.";
  byId("quote-hint").textContent = listedFare
    ? "Enter the driver’s price to compare it with the listed fare."
    : "Enter the driver’s price to compare it with the estimate.";
  byId("calculation-label").textContent = listedFare
    ? "Fare source"
    : "How this fare was estimated";
}

function clearError() {
  byId("error").hidden = true;
  for (const field of [distance, dropoff, quote]) field.removeAttribute("aria-invalid");
}

function showError(field, message) {
  const error = byId("error");
  field.setAttribute("aria-invalid", "true");
  error.textContent = message;
  error.hidden = false;
  field.focus();
}

function resetResult() {
  byId("result").hidden = true;
  byId("empty-result").hidden = false;
}

function setMode(useDemo) {
  demoMode = useDemo;
  byId("distance-mode").setAttribute("aria-pressed", String(!useDemo));
  byId("route-mode").setAttribute("aria-pressed", String(useDemo));
  byId("distance-fields").hidden = useDemo;
  byId("route-fields").hidden = !useDemo;
  updateFareMode();
  clearError();
  resetResult();
}

function readDecimal(raw) {
  const text = raw.trim();
  return /^(?:\d+(?:[.,]\d{1,2})?|[.,]\d{1,2})$/.test(text)
    ? Number(text.replace(",", "."))
    : NaN;
}

function estimateFare(distanceKm, discounted) {
  // Use the nearest whole-kilometer row of the national fare guide.
  const extraKilometers = Math.max(0, Math.round(distanceKm) - 4);
  const unrounded = 1700 + 240 * extraKilometers;
  const centavos = Math.round((unrounded * (discounted ? 80 : 100)) / 2500) * 25;
  return { extraKilometers, centavos };
}

function showComparison(asked, fare, listedFare) {
  comparison.hidden = asked === null || fare === null;
  comparison.className = "";
  if (comparison.hidden) return;
  const reference = listedFare ? "the listed fare" : "the estimate";
  const gap = asked - fare;
  if (gap === 0) {
    comparison.textContent = "Amount asked matches " + reference + ".";
    return;
  }
  const direction = gap > 0 ? "above" : "below";
  comparison.className = direction;
  comparison.textContent = "Amount asked: " + money(asked) + " · " +
    money(Math.abs(gap)) + " " + direction + " " + reference + ".";
}

function showResult(centavos, summary, calculation, asked, listedFare = false) {
  const hasFare = centavos !== null;
  byId("amount").hidden = !hasFare;
  byId("amount").textContent = hasFare ? money(centavos) : "";
  byId("fare-unavailable").hidden = hasFare;
  byId("trip-summary").textContent = summary;
  byId("calculation").textContent = calculation;
  byId("calculation").parentElement.hidden = !calculation;
  showComparison(asked, centavos, listedFare);
  byId("empty-result").hidden = true;
  byId("result").hidden = false;

  if (matchMedia("(max-width: 700px)").matches) {
    byId("result-heading").scrollIntoView({ block: "center" });
  }
}

function showGeneralTriasTrip(from, to, asked) {
  let distanceTenths = null;
  let fare = null;
  if (from === lancaster) {
    distanceTenths = to.tenthsFromLancaster ?? to.tenths;
    fare = to.fare;
  } else if (from !== petron && to !== petron) {
    distanceTenths = Math.abs(from.tenths - to.tenths);
    if (from === monterey) fare = to.fareFromMonterey;
  }

  const distanceLabel = distanceTenths === null
    ? "Distance not listed"
    : kilometers.format(distanceTenths / 10) + " km";
  const summary = from.name + " → " + to.name + " · " + distanceLabel;
  showResult(fare, summary, fare === null
    ? ""
    : "This fare is listed for the trip in the General Trias demo data.", asked, true);
}

setRoute();
route.addEventListener("change", setRoute);
pickup.addEventListener("change", () => {
  if (route.value === "general-trias") setDropoffs();
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  clearError();
  const generalTrias = demoMode && route.value === "general-trias";
  const stops = generalTrias ? generalTriasStops : bayanStops;
  const from = stops[Number(pickup.value)];
  const to = stops[Number(dropoff.value)];
  if (demoMode && from === to) {
    showError(dropoff, "Choose a drop-off different from your pickup.");
    return;
  }
  const km = demoMode && !generalTrias
    ? Math.abs(from.tenths - to.tenths) / 10
    : readDecimal(distance.value);
  if (!demoMode && (!Number.isFinite(km) || km <= 0 || km > 50)) {
    showError(distance, "Enter a distance greater than 0 and up to 50 km.");
    return;
  }
  const asked = quote.value.trim() ? Math.round(readDecimal(quote.value) * 100) : null;
  if (asked !== null && (!Number.isSafeInteger(asked) || asked <= 0 || asked > 999999)) {
    showError(quote, "Enter an amount from ₱0.01 to ₱9,999.99, or leave it blank.");
    return;
  }

  if (generalTrias) {
    showGeneralTriasTrip(from, to, asked);
    return;
  }

  const kmLabel = kilometers.format(km) + " km";
  const trip = (demoMode ? from.name + " → " + to.name + " · " : "") + kmLabel;
  const discounted = new FormData(form).get("rider") === "discounted";
  const fare = estimateFare(km, discounted);
  const distanceRule = fare.extraKilometers
    ? "₱17.00 for the first 4 km plus ₱2.40 × " + fare.extraKilometers + " additional km."
    : "₱17.00 for the first 4 km.";
  const calculation = distanceRule +
    (discounted ? " A 20% discount applies." : "") +
    " This estimate uses the nearest whole-kilometer guide row, then rounds the fare to the nearest ₱0.25.";
  showResult(fare.centavos, trip + " · " + (discounted ? "Discounted fare" : "Regular fare"),
    calculation, asked);
});

for (const eventName of ["input", "change"]) {
  form.addEventListener(eventName, () => {
    clearError();
    resetResult();
  });
}
byId("distance-mode").addEventListener("click", () => setMode(false));
byId("route-mode").addEventListener("click", () => setMode(true));

const art = byId("jeep-art");
art.addEventListener("load", () => { art.hidden = false; });
if (!art.getAttribute("src")) art.src = "jeepney.webp";
if (art.complete && art.naturalWidth) art.hidden = false;

const install = byId("install");
let installPrompt;
window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  installPrompt = event;
  install.hidden = false;
});
window.addEventListener("appinstalled", () => { install.hidden = true; });
install.addEventListener("click", async () => {
  if (!installPrompt) return;
  install.hidden = true;
  await installPrompt.prompt();
  installPrompt = null;
});
if (window.isSecureContext && "serviceWorker" in navigator && /^https?:$/.test(location.protocol)) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
