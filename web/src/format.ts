const currency = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 6,
});
const decimal = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

export const usd = (value: number) => currency.format(value);
export const number = (value: number) => decimal.format(value);
export const duration = (seconds: number | null | undefined) =>
  seconds == null
    ? "—"
    : seconds < 1
      ? number(seconds * 1000) + " ms"
      : number(seconds) + " s";
