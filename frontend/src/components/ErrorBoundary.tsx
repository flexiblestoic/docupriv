import { Component, type ReactNode } from 'react'
import { Button } from './ui/button'

interface Props {
  title: string
  description?: string
  resetKey?: string
  onRetry?: () => void
  children: ReactNode
}

interface State {
  error: Error | null
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidUpdate(previous: Props) {
    if (previous.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null })
    }
  }

  private handleRetry = () => {
    this.setState({ error: null })
    this.props.onRetry?.()
  }

  render() {
    if (this.state.error) {
      return (
        <div className="pane-error" role="alert">
          <h3>{this.props.title}</h3>
          <p>{this.props.description ?? 'Les données reçues sont incomplètes ou inattendues. Le reste du poste reste disponible.'}</p>
          <details>
            <summary>Détail technique</summary>
            <code>{this.state.error.message}</code>
          </details>
          <Button variant="secondary" onClick={this.handleRetry}>Réessayer ce panneau</Button>
        </div>
      )
    }
    return this.props.children
  }
}
