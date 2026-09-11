import { CheckCircle, Phone, PhoneCall, X } from 'lucide-react';

interface VerifyCallerModalProps {
  onClose: () => void;
}

const VERIFICATION_STEPS = [
  'Call the person back using a known, trusted phone number from your records.',
  'Confirm identity through an independent communication channel (e.g., email, official messaging app).',
  'Require step-up authentication before proceeding with sensitive actions.',
  'Do NOT proceed based solely on the current call if VoxShield has detected spoofing risk.',
] as const;

export function VerifyCallerModal({ onClose }: VerifyCallerModalProps) {
  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="vcm-title"
      onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}
    >
      <div className="modal-panel vcm-panel">
        {/* Header */}
        <div className="modal-header">
          <div className="modal-title-group">
            <PhoneCall size={18} className="modal-icon modal-icon-verify" aria-hidden="true" />
            <div>
              <div className="modal-eyebrow">Recommended Verification Workflow</div>
              <h2 id="vcm-title" className="modal-title">Verification Required</h2>
            </div>
          </div>
          <button
            type="button"
            className="modal-close-btn"
            onClick={onClose}
            aria-label="Close verification workflow"
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        {/* Body */}
        <div className="modal-body">
          <p className="modal-description">
            VoxShield has detected elevated voice impersonation risk. Follow these steps before proceeding
            with any sensitive actions.
          </p>

          <ul className="vcm-steps" aria-label="Caller verification steps">
            {VERIFICATION_STEPS.map((step, i) => (
              <li key={i} className="vcm-step">
                <CheckCircle size={15} className="vcm-step-icon" aria-hidden="true" />
                <span>{step}</span>
              </li>
            ))}
          </ul>

          <div className="modal-notice">
            <Phone size={14} aria-hidden="true" />
            <span>
              This is a <strong>recommended workflow</strong>. VoxShield does not initiate or terminate
              real telephone calls.
            </span>
          </div>
        </div>

        {/* Footer */}
        <div className="modal-footer">
          <button
            type="button"
            className="modal-btn modal-btn-primary"
            onClick={onClose}
            aria-label="Acknowledge and close verification workflow"
          >
            Acknowledged — Verify Caller
          </button>
        </div>
      </div>
    </div>
  );
}
