/**
 * @file Behavior of the token page (`GET /login`).
 *
 * Responsibilities:
 * - Send the password (when one is set) or the token to `POST /api/session` and, once it is accepted, open the page that
 *   asked for the login.
 * - Show the reason of a refusal and give the focus back to the field.
 *
 * @package llm_http_server.ui.login
 * @llmdoc The credential only lives in the field and in the request body: it is never stored, logged or put in a URL. The
 *         page starts in password mode when the server reports `data-password-set="true"`, and offers the token as a way
 *         back for recovery and for API clients.
 */
'use strict';

(() => {
  const DESTINOS = ['/', '/chat'];
  const form = document.getElementById('form');
  const button = document.getElementById('signIn');
  const error = document.getElementById('error');
  const explanation = document.getElementById('explanation');
  const passwordGroup = document.getElementById('password-group');
  const tokenGroup = document.getElementById('token-group');
  const passwordField = document.getElementById('password');
  const tokenField = document.getElementById('token');
  const switchMode = document.getElementById('switchMode');
  const passwordSet = document.documentElement.dataset.passwordSet === 'true';

  let mode = passwordSet ? 'password' : 'token';

  /**
   * Return the page to open after the login.
   * @returns {string} `next` of the URL when it is one of `DESTINOS`, or `/`.
   * @llmdoc The closed list keeps a link from sending the user to another site after the login.
   */
  function target() {
    const request = new URLSearchParams(location.search).get('next');
    return DESTINOS.includes(request) ? request : '/';
  }

  /**
   * The field of the mode now shown.
   * @returns {HTMLElement} Password or token input.
   */
  function activeField() {
    return mode === 'password' ? passwordField : tokenField;
  }

  /**
   * Show the field of the current mode, hide the other, and adjust the text and the toggle.
   * @returns {void}
   */
  function applyMode() {
    const isPassword = mode === 'password';
    passwordGroup.hidden = !isPassword;
    tokenGroup.hidden = isPassword;
    explanation.textContent = isPassword
      ? 'Enter your password.'
      : 'This server asks for an access token. Use the token it was started with.';
    switchMode.hidden = !passwordSet;
    switchMode.textContent = isPassword ? 'Use access token instead' : 'Use password instead';
    activeField().focus();
  }

  /**
   * Show or clear the error message.
   * @param {string} message Text; an empty string clears it.
   * @returns {void}
   * @llmdoc Marks the field as invalid for screen readers, and selects its content so the next key replaces it.
   */
  function showError(message) {
    error.textContent = message;
    const field = activeField();
    if (message) {
      field.setAttribute('aria-invalid', 'true');
      field.focus();
      field.select();
    } else {
      field.removeAttribute('aria-invalid');
    }
  }

  /**
   * Lock the form while the request is in progress.
   * @param {boolean} active True while waiting for the server.
   * @returns {void}
   * @llmdoc The field stays editable, because disabling it would take the focus away.
   */
  function setSending(active) {
    button.disabled = active;
    button.textContent = active ? 'Signing in…' : 'Sign in';
  }

  /**
   * Exchange the password or the token for a session cookie and leave the page.
   * @returns {Promise<void>}
   * @llmdoc Calls `fetch` directly: here a 401 means a wrong credential, not an expired session. After success the button
   *         stays locked until the next page opens, and `replace` keeps the login out of the browser history.
   */
  async function signIn() {
    if (button.disabled) return;
    const field = activeField();
    const value = field.value.trim();
    if (!value) {
      showError(mode === 'password' ? 'Enter the password.' : 'Enter the access token.');
      return;
    }
    showError('');
    setSending(true);
    try {
      const answer = await fetch('/api/session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(mode === 'password' ? { password: value } : { token: value }),
      });
      if (answer.ok) {
        field.value = '';
        location.replace(target());
        return;
      }
      const body = await answer.json().catch(() => null);
      let message;
      if (answer.status === 401) {
        message = mode === 'password' ? 'Invalid password. Check it and try again.'
          : 'Invalid token. Check it and try again.';
      } else if (answer.status === 429) {
        message = (body && body.error) || 'Too many attempts. Wait a minute and try again.';
      } else {
        message = `Could not sign in: ${(body && body.error) || `HTTP ${answer.status}`}.`;
      }
      showError(message);
    } catch (failure) {
      showError('Could not reach the server. Check that it is running and try again.');
    }
    setSending(false);
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    signIn();
  });
  switchMode.addEventListener('click', () => {
    mode = mode === 'password' ? 'token' : 'password';
    showError('');
    applyMode();
  });
  for (const field of [passwordField, tokenField]) {
    field.addEventListener('input', () => { if (error.textContent) showError(''); });
  }
  applyMode();
})();
