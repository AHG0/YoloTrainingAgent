import { useId, type ReactNode } from "react";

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
  const titleId = useId();
  const Root = title || subtitle ? "section" : "div";
  return (
    <Root className="card" aria-labelledby={title || subtitle ? titleId : undefined}>
      {showHeader && (
        <header className="card__header">
          <div className="card__title">
            {icon}
            <div className="card__title-text">
              {title && (
                <h2 id={titleId} className="card__heading">
                  {title}
                </h2>
              )}
              {subtitle && <span id={title ? undefined : titleId}>{subtitle}</span>}
            </div>
          </div>
          {actions && <div className="card__actions">{actions}</div>}
        </header>
      )}
      <div className={`card__body ${flush ? "card__body--flush" : ""}`.trim()}>
        {children}
      </div>
    </Root>
  );
}
