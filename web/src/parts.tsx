import { createContext, useContext } from "react";
import { type Images, key } from "./api";

export const ImagesContext = createContext<Images>({ champions: {}, teams: {} });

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

const initials = (team: string) => {
  const words = team.split(/[\s.]+/).filter(Boolean);
  return words.length > 1 ? words.slice(0, 2).map((w) => w[0]).join("") : team.slice(0, 2);
};

export function TeamLogo({ team }: { team: string }) {
  const src = useContext(ImagesContext).teams[key(team)];
  return (
    <span className="logo" aria-hidden="true">
      {src ? <img src={src} alt="" /> : initials(team).toUpperCase()}
    </span>
  );
}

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
