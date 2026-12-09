import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App.jsx";

// 화면이 렌더링 중 오류로 통째로 비어 보이는 대신 오류 내용을 보여줌 (원인 파악용)
class ErrorBoundary extends React.Component {
  constructor(props) { super(props); this.state = { err: null }; }
  static getDerivedStateFromError(err) { return { err }; }
  render() {
    if (!this.state.err) return this.props.children;
    return (
      <div style={{ maxWidth: 760, margin: "40px auto", padding: 20, fontFamily: "sans-serif", fontSize: 14 }}>
        <b>화면을 그리는 중 오류가 났습니다.</b>
        <pre style={{ whiteSpace: "pre-wrap", background: "#F8F9FA", padding: 12, borderRadius: 8, marginTop: 10 }}>{String(this.state.err?.stack || this.state.err)}</pre>
        <div style={{ color: "#868E96" }}>이 내용을 그대로 복사해서 알려 주세요.</div>
      </div>
    );
  }
}

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </React.StrictMode>
);
