import { AlertTriangle, CheckCircle, Lock, Radio, ShieldAlert } from 'lucide-react';

const WORKFLOW_STEPS = [
  { id: 'detect',  icon: Radio,        label: 'Detect',  desc: 'AI voice analysis' },
  { id: 'assess',  icon: ShieldAlert,  label: 'Assess',  desc: 'Risk fusion engine' },
  { id: 'alert',   icon: AlertTriangle,label: 'Alert',   desc: 'Security notification' },
  { id: 'verify',  icon: CheckCircle,  label: 'Verify',  desc: 'Caller authentication' },
  { id: 'prevent', icon: Lock,         label: 'Prevent', desc: 'Block / Escalate' },
] as const;

type WorkflowStepId = typeof WORKFLOW_STEPS[number]['id'];

interface PreventionWorkflowProps {
  activeStep?: WorkflowStepId;
  verifiedCompleted?: boolean;
  preventCompleted?: boolean;
  isHighThreat?: boolean;
}

export function PreventionWorkflow({
  activeStep = 'detect',
  verifiedCompleted = false,
  preventCompleted = false,
  isHighThreat = false,
}: PreventionWorkflowProps) {
  const activeIdx = WORKFLOW_STEPS.findIndex((s) => s.id === activeStep);

  return (
    <div className="prevention-workflow" aria-label="VoxShield Security Response Workflow">
      <div className="pw-header-row">
        <span className="pw-label">Prevention & Response Lifecycle</span>
        <span className="pw-sublabel">Automated Detection ➔ Operator Intervention</span>
      </div>

      <div className="pw-steps" role="list">
        {WORKFLOW_STEPS.map((step, i) => {
          const Icon = step.icon;
          const isAutomated = i < 3; // detect, assess, alert are automated
          const isActive = step.id === activeStep;
          const isDone = isAutomated ? i < activeIdx : (step.id === 'verify' ? verifiedCompleted : preventCompleted);

          // Operator intervention state: distinguish Recommended from Completed
          let statusBadge: { text: string; type: 'active' | 'recommended' | 'completed' | 'standby' } | null = null;
          if (step.id === 'alert' && isActive) {
            statusBadge = { text: 'Triggered', type: 'active' };
          } else if (step.id === 'verify') {
            if (verifiedCompleted) {
              statusBadge = { text: 'Completed', type: 'completed' };
            } else if (isHighThreat) {
              statusBadge = { text: 'Recommended', type: 'recommended' };
            }
          } else if (step.id === 'prevent') {
            if (preventCompleted) {
              statusBadge = { text: 'Completed', type: 'completed' };
            } else if (isHighThreat) {
              statusBadge = { text: 'Recommended', type: 'recommended' };
            }
          } else if (isDone) {
            statusBadge = { text: 'Done', type: 'completed' };
          }

          return (
            <div key={step.id} className="pw-step-group" role="listitem">
              <div
                className={`pw-step ${isActive ? 'pw-step-active' : ''} ${isDone ? 'pw-step-done' : ''} ${!isDone && !isActive ? 'pw-step-upcoming' : ''}`}
                aria-current={isActive ? 'step' : undefined}
                title={step.desc}
              >
                <div className="pw-step-icon" aria-hidden="true">
                  <Icon size={14} />
                </div>
                <div className="pw-step-label">{step.label}</div>
                <div className="pw-step-desc">{step.desc}</div>
                {statusBadge && (
                  <span className={`pw-status-badge pw-badge-${statusBadge.type}`}>
                    {statusBadge.text}
                  </span>
                )}
              </div>
              {i < WORKFLOW_STEPS.length - 1 && (
                <div
                  className={`pw-connector ${isDone || isActive ? 'pw-connector-active' : ''}`}
                  aria-hidden="true"
                />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

