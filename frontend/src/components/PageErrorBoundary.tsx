import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";

type Props = {
  children: ReactNode;
  resetKey: string;
};

type State = {
  error: Error | null;
};

export class PageErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: unknown): State {
    return {
      error: error instanceof Error ? error : new Error(String(error)),
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Page rendering failed", error, info.componentStack);
  }

  componentDidUpdate(previousProps: Props) {
    if (previousProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null });
    }
  }

  render() {
    if (!this.state.error) return this.props.children;

    return (
      <div className="page-error" role="alert">
        <AlertTriangle size={28} aria-hidden="true" />
        <div className="page-error__content">
          <strong>页面加载失败</strong>
          <span>页面资源可能已更新或暂时不可用，请刷新后重试。</span>
          {import.meta.env.DEV && (
            <code className="page-error__detail">{this.state.error.message}</code>
          )}
        </div>
        <button className="btn btn--primary" type="button" onClick={() => window.location.reload()}>
          <RotateCcw size={15} aria-hidden="true" />
          刷新页面
        </button>
      </div>
    );
  }
}
