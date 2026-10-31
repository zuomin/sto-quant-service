import { Link, Route, Routes } from "react-router-dom";
import { Home } from "./pages/Home";
import { Shell } from "./pages/Shell";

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
      <Route path="*" element={<Missing />} />
    </Routes>
  );
}
