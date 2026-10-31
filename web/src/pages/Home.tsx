import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiGet, errorLines, type CapabilitiesRecord } from "../api";
import { JOB_TYPE_LABEL, JOB_TYPES } from "../copy";
import { NavLinks, Shell } from "./Shell";

export function Home() {
  const [registered, setRegistered] = useState<Set<string> | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    const ac = new AbortController();
    apiGet<CapabilitiesRecord>("/api/v1/capabilities", ac.signal)
      .then((data) => setRegistered(new Set(data.job_types)))
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setError(reason);
      });
    return () => ac.abort();
  }, []);

  const failed = error != null;
  return (
    <Shell showNav={false}>
      {errorLines(error).map((line) => (
        <p key={line}>{line}</p>
      ))}
      <ul className="entries">
        {JOB_TYPES.map((type) => {
          const known = registered?.has(type) === true;
          if (failed || known) {
            return (
              <li key={type}>
                <Link className="entry" to={`/jobs/new/${type}`}>
                  {JOB_TYPE_LABEL[type]}
                </Link>
              </li>
            );
          }
          return (
            <li key={type} className="entry">
              <span>{JOB_TYPE_LABEL[type]}</span>
              {registered ? <span className="note">当前环境未注册</span> : null}
            </li>
          );
        })}
      </ul>
      <footer>
        <NavLinks />
      </footer>
    </Shell>
  );
}
