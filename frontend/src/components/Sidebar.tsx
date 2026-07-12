import type { ReactNode } from "react";
import { BarChart3, Boxes, LayoutDashboard, WandSparkles } from "lucide-react";
import type { PageKey } from "../navigation";
type NavItem = { key: PageKey; label: string; icon: ReactNode };
type Props = { current: PageKey; onNavigate: (key: PageKey) => void; pendingReviews?: number };
export function Sidebar({ current, onNavigate }: Props) {
  const groups: Array<{ label: string; items: NavItem[] }> = [
    { label: "核心", items: [{ key: "dashboard", label: "总览", icon: <LayoutDashboard size={16} /> }, { key: "training-agent", label: "训练 Agent", icon: <WandSparkles size={16} /> }] },
    { label: "模型资产", items: [{ key: "trainer", label: "模型与权重", icon: <Boxes size={16} /> }, { key: "eval-report", label: "评估与发布", icon: <BarChart3 size={16} /> }] },
  ];
  return <aside className="sidebar"><div className="sidebar__brand"><div className="sidebar__brand-icon">G</div><div className="sidebar__brand-text"><strong>GDSAgent</strong><span>Agentic MLOps</span></div></div><nav className="sidebar__nav" aria-label="primary">{groups.map((group) => <div className="sidebar__group" key={group.label}><div className="sidebar__group-label">{group.label}</div>{group.items.map((item) => <button key={item.key} type="button" className={`nav-item ${current === item.key ? "active" : ""}`} onClick={() => onNavigate(item.key)}>{item.icon}<span className="nav-item__label">{item.label}</span></button>)}</div>)}</nav><div className="sidebar__footer"><div>训练服务在线</div><div>YOLO / Agent / MLOps</div></div></aside>;
}
