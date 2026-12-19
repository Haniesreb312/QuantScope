import { lazy, Suspense } from 'react'
import LoadingState from './components/feedback/LoadingState'
import {
  BrowserRouter,
  Navigate,
  Route,
  Routes,
} from 'react-router-dom'

import {
  QueryClient,
  QueryClientProvider,
} from '@tanstack/react-query'

import AppLayout from './layouts/AppLayout'
import OverviewPage from './pages/OverviewPage'
const MarketExplorerPage = lazy(() => import('./pages/MarketExplorerPage'))
const PortfolioOptimizerPage = lazy(() => import('./pages/PortfolioOptimizerPage'))
const MonteCarloPage = lazy(() => import('./pages/MonteCarloPage'))
const BacktestingPage = lazy(() => import('./pages/BacktestingPage'))
const MLLaboratoryPage = lazy(() => import('./pages/MLLaboratoryPage'))

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 60_000,
      refetchOnWindowFocus: false,
      retry: false,
    },

    mutations: {
      retry: false,
    },
  },
})

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Suspense fallback={<LoadingState message="Loading workspace..." />}>
          <Routes>
            <Route element={<AppLayout />}>
              <Route
                index
                element={<OverviewPage />}
              />

              <Route
                path="/market"
                element={<MarketExplorerPage />}
              />

              <Route
                path="/portfolio"
                element={<PortfolioOptimizerPage />}
              />

              <Route
                path="/simulation"
                element={<MonteCarloPage />}
              />

              <Route
                path="/backtesting"
                element={<BacktestingPage />}
              />

              <Route
                path="/ml"
                element={<MLLaboratoryPage />}
              />

              <Route
                path="*"
                element={<Navigate to="/" replace />}
              />
            </Route>
          </Routes>
        </Suspense>
      </BrowserRouter>
    </QueryClientProvider>
  )
}
