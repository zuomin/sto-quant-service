import { Link, Route, Routes } from "react-router-dom";
import { CalibrationSets } from "./pages/CalibrationSets";
import { Capabilities } from "./pages/Capabilities";
import { Home } from "./pages/Home";
import { JobDetail } from "./pages/JobDetail";
import { Jobs } from "./pages/Jobs";
import { Models } from "./pages/Models";
import { Shell } from "./pages/Shell";
import { Wizard } from "./pages/Wizard";

function Missing() {
  return (
    <Shell showNav>
      <p>页面不存在</p>
      <p>
        <Link to="/">回到首页</Link>
      </p>
    </Shell>
  );
}

export function App() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/jobs/new/:type" element={<Wizard />} />
      <Route path="/jobs" element={<Jobs />} />
      <Route path="/jobs/:id" element={<JobDetail />} />
      <Route path="/models" element={<Models />} />
      <Route path="/calibration-sets" element={<CalibrationSets />} />
      <Route path="/capabilities" element={<Capabilities />} />
      <Route path="*" element={<Missing />} />
    </Routes>
  );
}
