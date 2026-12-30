import type { ReactNode } from "react";

type IconName = "core" | "chat" | "network" | "documents" | "settings" | "search" | "layers" | "check" | "send" | "arrow" | "plus" | "minus" | "reset";
const paths: Record<IconName, ReactNode> = {
  core: <><circle cx="12" cy="12" r="3.1"/><ellipse cx="12" cy="12" rx="10" ry="4.4" transform="rotate(-35 12 12)"/><ellipse cx="12" cy="12" rx="10" ry="4.4" transform="rotate(35 12 12)"/></>,
  chat: <path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5H6l-3 2v-7a7.5 7.5 0 0 1 7.5-9H13a7.5 7.5 0 0 1 7 6.5Z"/>,
  network: <><circle cx="12" cy="5" r="2.3"/><circle cx="5" cy="17" r="2.3"/><circle cx="19" cy="17" r="2.3"/><path d="m10.8 7-4.5 8m6.9-8 4.5 8M7.3 17h9.4"/></>,
  documents: <><path d="M6 3h8l4 4v14H6z"/><path d="M14 3v5h4M9 12h6m-6 4h6"/></>,
  settings: <><path d="M4 7h16M4 12h16M4 17h16"/><circle cx="8" cy="7" r="2" fill="currentColor" stroke="none"/><circle cx="15" cy="12" r="2" fill="currentColor" stroke="none"/><circle cx="10" cy="17" r="2" fill="currentColor" stroke="none"/></>,
  search: <><circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 4 4"/></>,
  layers: <><path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/></>,
  check: <><path d="M12 3 20 6v5c0 5-4 8-8 10-4-2-8-5-8-10V6l8-3Z"/><path d="m8 12 3 3 5-5"/></>,
  send: <><path d="m4 12 16-8-5 16-4-7-7-1Zm7 1 9-9"/></>,
  arrow: <path d="M5 12h14m-6-6 6 6-6 6"/>,
  plus: <path d="M12 5v14M5 12h14"/>,
  minus: <path d="M5 12h14"/>,
  reset: <><path d="M4 10a8 8 0 1 1 1 6M4 10V4m0 6h6"/></>,
};
export function Icon({name,size=20}: {name:IconName;size?:number}) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">{paths[name]}</svg>;
}

