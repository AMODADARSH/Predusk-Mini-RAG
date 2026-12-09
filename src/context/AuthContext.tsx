import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from 'react';
import {
  User,
  linkWithPopup,
  onAuthStateChanged,
  signInAnonymously,
  signInWithPopup,
  signOut as firebaseSignOut,
} from 'firebase/auth';
import { auth, googleAuthProvider } from '../lib/firebase.ts';

interface AuthContextValue {
  user: User | null;
  loading: boolean;
  isGuest: boolean;
  anonymousDisabled: boolean;
  authError: string | null;
  signInWithGoogle: () => Promise<void>;
  startGuestSession: () => Promise<void>;
  signOut: () => Promise<void>;
  getToken: () => Promise<string | null>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const [anonymousDisabled, setAnonymousDisabled] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const attemptedAutoGuest = useRef(false);

  const startGuestSession = useCallback(async () => {
    setAuthError(null);
    try {
      await signInAnonymously(auth);
      setAnonymousDisabled(false);
    } catch (error) {
      const err = error as { code?: string; message?: string };
      if (
        err.code === 'auth/admin-restricted-operation' ||
        err.code === 'auth/operation-not-allowed'
      ) {
        setAnonymousDisabled(true);
        setAuthError(
          'Anonymous guest sessions are not enabled in Firebase Authentication yet. Enable the Anonymous provider in Firebase Console or continue with Google.'
        );
      } else {
        setAuthError(err.message || 'Unable to start a guest workspace session.');
      }
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const unsubscribe = onAuthStateChanged(auth, (firebaseUser) => {
      if (firebaseUser) {
        setUser(firebaseUser);
        setAuthError(null);
        setLoading(false);
        return;
      }

      setUser(null);

      // Automatically provision a zero-friction isolated guest session on first load
      if (!attemptedAutoGuest.current) {
        attemptedAutoGuest.current = true;
        void startGuestSession();
      } else {
        setLoading(false);
      }
    });
    return () => unsubscribe();
  }, [startGuestSession]);

  const signInWithGoogle = useCallback(async () => {
    setAuthError(null);
    try {
      // Preserve existing guest documents by upgrading the anonymous account when possible
      if (auth.currentUser?.isAnonymous) {
        try {
          await linkWithPopup(auth.currentUser, googleAuthProvider);
          setUser(auth.currentUser);
          return;
        } catch (linkErr) {
          const code = (linkErr as { code?: string }).code;
          if (code === 'auth/credential-already-in-use') {
            await signInWithPopup(auth, googleAuthProvider);
            return;
          }
          throw linkErr;
        }
      }
      await signInWithPopup(auth, googleAuthProvider);
    } catch (error) {
      const err = error as { code?: string; message?: string };
      if (err.code === 'auth/popup-closed-by-user') {
        setAuthError('Sign-in popup was closed before completing authentication.');
      } else if (err.code === 'auth/popup-blocked') {
        setAuthError('Pop-up was blocked by your browser. Please allow pop-ups and try again.');
      } else {
        setAuthError(err.message || 'Unable to sign in with Google.');
      }
    }
  }, []);

  const signOut = useCallback(async () => {
    setAuthError(null);
    attemptedAutoGuest.current = false;
    await firebaseSignOut(auth);
  }, []);

  const getToken = useCallback(async (): Promise<string | null> => {
    if (!auth.currentUser) return null;
    return auth.currentUser.getIdToken();
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        isGuest: Boolean(user?.isAnonymous),
        anonymousDisabled,
        authError,
        signInWithGoogle,
        startGuestSession,
        signOut,
        getToken,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider');
  }
  return ctx;
}
