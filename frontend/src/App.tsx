import { Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import ContourDetailPage from "./pages/ContourDetailPage";
import ContoursPage from "./pages/ContoursPage";
import HomePage from "./pages/HomePage";
import MockStreamPage from "./pages/MockStreamPage";
import SourceUriBuilderPage from "./pages/SourceUriBuilderPage";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<HomePage />} />
        <Route path="contours" element={<ContoursPage />} />
        <Route path="contours/:contourId" element={<ContourDetailPage />} />
        <Route path="stream" element={<MockStreamPage />} />
        <Route path="source-uri" element={<SourceUriBuilderPage />} />
      </Route>
    </Routes>
  );
}
