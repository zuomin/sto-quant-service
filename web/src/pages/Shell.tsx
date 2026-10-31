import type { ReactNode } from "react";
import { Link, NavLink } from "react-router-dom";

export const NAV = [
  { to: "/jobs", label: "任务" },
  { to: "/models", label: "模型" },
  { to: "/calibration-sets", label: "校准集" },
  { to: "/capabilities", label: "环境" },
] as const;

export function NavLinks() {
  return (
    <nav>
      {NAV.map((item) => (
        <NavLink key={item.to} to={item.to} className={({ isActive }) => (isActive ? "current" : undefined)}>
          {item.label}
        </NavLink>
      ))}
    </nav>
  );
}

export function Shell({ showNav, children }: { showNav: boolean; children: ReactNode }) {
  return (
    <div className="column">
      <header>
        <Link to="/" className="brand">
          sto-quant-service
        </Link>
        {showNav ? <NavLinks /> : null}
      </header>
      {children}
    </div>
  );
}
