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
import MarketExplorerPage from './pages/MarketExplorerPage'
import PortfolioOptimizerPage from './pages/PortfolioOptimizerPage'
import MonteCarloPage from './pages/MonteCarloPage'
import BacktestingPage from './pages/BacktestingPage'
import MLLaboratoryPage from './pages/MLLaboratoryPage'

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
      </BrowserRouter>
    </QueryClientProvider>
  )
}
