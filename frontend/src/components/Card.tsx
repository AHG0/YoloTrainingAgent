import type { ReactNode } from "react";

type Props = {
  title?: ReactNode;
  subtitle?: ReactNode;
  icon?: ReactNode;
  actions?: ReactNode;
  flush?: boolean;
  children?: ReactNode;
};

export function Card({ title, subtitle, icon, actions, flush, children }: Props) {
  const showHeader = Boolean(title || subtitle || icon || actions);
  return (
    <section className="card">
      {showHeader && (
        <header className="card__header">
          <div className="card__title">
            {icon}
            <div className="card__title-text">
              {title && <strong>{title}</strong>}
              {subtitle && <span>{subtitle}</span>}
            </div>
          </div>
          {actions && <div className="card__actions">{actions}</div>}
        </header>
      )}
      <div className={`card__body ${flush ? "card__body--flush" : ""}`.trim()}>
        {children}
      </div>
    </section>
  );
}
