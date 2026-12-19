import { NavLink, Outlet } from 'react-router-dom'
import { navigation } from '../app/navigation'

function NavigationLinks() {
    return (
        <>
            {navigation.map((item) => (
                <NavLink
                    key={item.path}
                    to={item.path}
                    onClick={(event) => {
                        const menu = event.currentTarget.closest('details')
                        if (menu) menu.open = false
                    }}
                    end={item.path === '/'}
                    className={({ isActive }) =>
                        [
                            'block rounded-qs-md px-3 py-3 text-sm',
                            'transition-colors',
                            isActive
                                ? 'bg-qs-raised text-qs-accent'
                                : 'text-qs-muted hover:bg-qs-raised hover:text-qs-text',
                        ].join(' ')
                    }
                >
                    {item.label}
                </NavLink>
            ))}
        </>
    )
}

export default function AppLayout() {
    return (
        <div className="min-h-screen bg-qs-background text-qs-text">
            <a
                href="#main-content"
                className="sr-only focus:not-sr-only focus:fixed focus:z-50 focus:bg-qs-surface focus:p-4"
            >
                Skip to content
            </a>

            <aside className="fixed inset-y-0 left-0 hidden w-[228px] flex-col overflow-y-auto bg-qs-surface p-5 lg:flex">
                <NavLink
                    to="/"
                    className="text-2xl font-semibold tracking-tight text-qs-accent"
                >
                    QuantScope
                </NavLink>

                <p className="mt-4 text-xs uppercase text-qs-muted">
                    Research workspace
                </p>

                <nav
                    aria-label="Main navigation"
                    className="mt-5 flex flex-col gap-2"
                >
                    <NavigationLinks />
                </nav>

                <div className="mt-8">
                    <p className="text-xs uppercase text-qs-muted">
                        Research scope
                    </p>

                    <p className="mt-3 text-sm text-qs-text">
                        Historical market data
                    </p>

                    <p className="mt-2 text-xs text-qs-muted">
                        Historical research only
                    </p>
                </div>
            </aside>

            <header className="border-b border-qs-border bg-qs-surface p-4 lg:hidden">
                <NavLink
                    to="/"
                    className="text-xl font-semibold text-qs-accent"
                >
                    QuantScope
                </NavLink>

                <details className="mt-3">
                    <summary className="cursor-pointer rounded-qs-md bg-qs-raised p-3 text-sm text-qs-text">
                        Research tools
                    </summary>

                    <nav
                        aria-label="Mobile navigation"
                        className="mt-3 grid gap-1 sm:grid-cols-2"
                    >
                        <NavigationLinks />
                    </nav>
                </details>
            </header>

            <main
                id="main-content"
                className="min-w-0 px-4 py-6 sm:px-6 lg:ml-[228px] lg:p-7"
            >
                <div className="mx-auto max-w-[1800px]">
                    {import.meta.env.VITE_DEMO === 'true' && (
                        <p className="mb-5 rounded-qs-md border border-qs-warning/40 bg-qs-warning/5 px-4 py-3 text-sm text-qs-warning">
                            Demo · Synthetic prices for real ticker symbols. Results do not reflect actual market performance.
                        </p>
                    )}
                    <Outlet />

                    <footer className="mt-8 border-t border-qs-border pt-4 text-xs text-qs-muted">
                        QuantScope · Historical research only · Not
                        investment advice
                    </footer>
                </div>
            </main>
        </div>
    )
}
