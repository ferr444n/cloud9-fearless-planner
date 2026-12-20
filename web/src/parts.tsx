import { createContext, useContext } from "react";
import { type Images, key } from "./api";

export const ImagesContext = createContext<Images>({ champions: {}, event: {} });

/** A champion's picture. The name is always written next to it, so it has no alt text. */
export function Portrait({ name, kind = "icon" }: { name: string; kind?: "icon" | "tile" }) {
  const images = useContext(ImagesContext).champions[key(name)];
  const src = images?.[kind] ?? images?.icon;
  return src ? (
    <img className={kind} src={src} alt="" loading="lazy" />
  ) : (
    <span className={`${kind} no-image`} aria-hidden="true">
      {name.slice(0, 2)}
    </span>
  );
}

/** Who the app was made for. Written as text unless the logos were downloaded. */
export function EventCredit() {
  const { cloud9, jetbrains } = useContext(ImagesContext).event;
  return (
    <p className="event">
      <span className="sr">Made for the </span>
      {cloud9 && jetbrains ? (
        <>
          <img src={cloud9} alt="Cloud9" />
          <span aria-hidden="true">×</span>
          <img src={jetbrains} alt="JetBrains" />
        </>
      ) : (
        "Cloud9 × JetBrains"
      )}
      <span className="sr"> hackathon</span>
    </p>
  );
}

export const signed = (points: number) =>
  `${points > 0 ? "+" : points < 0 ? "−" : ""}${Math.abs(points).toFixed(1)}`;

export interface Option<T> {
  value: T;
  label: string;
}

export function Choice<T extends string | number>(props: {
  legend: string;
  hideLegend?: boolean;
  options: Option<T>[];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <fieldset className="choice">
      <legend className={props.hideLegend ? "sr" : undefined}>{props.legend}</legend>
      {props.options.map((o) => (
        <label key={o.value}>
          <input
            type="radio"
            name={props.legend}
            checked={o.value === props.value}
            onChange={() => props.onChange(o.value)}
          />
          <span>{o.label}</span>
        </label>
      ))}
    </fieldset>
  );
}
