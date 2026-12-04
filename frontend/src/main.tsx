/**
 * Entry point: draws <App /> into index.html's #root, with the theme (index.css).
 * StrictMode runs extra checks in development only (it renders twice to find bugs).
 */
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "@/App";
import "@/index.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
