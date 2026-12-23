import type { Config } from "tailwindcss";
import tailwindcssAnimate from "tailwindcss-animate";

const STEPS = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900];
/** A colour scale whose steps come from index.css, where each theme has its own. */
const scale = (name: string) =>
	Object.fromEntries(STEPS.map(step => [step, `rgb(var(--${name}-${step}) / <alpha-value>)`]));

export default {
	darkMode: ["class"],
	content: [
		"./pages/**/*.{ts,tsx}",
		"./components/**/*.{ts,tsx}",
		"./app/**/*.{ts,tsx}",
		"./src/**/*.{ts,tsx}",
	],
	prefix: "",
	theme: {
		container: {
			center: true,
			padding: '1.75rem',
			screens: {
				'2xl': '1260px'
			}
		},
		extend: {
			fontFamily: {
				'sans': ['Inter', '-apple-system', 'BlinkMacSystemFont', '"Segoe UI"', 'Roboto', '"Helvetica Neue"', 'Arial', 'sans-serif'],
				'inter': ['Inter', 'sans-serif'],
			},
			boxShadow: {
				'aws-sm': '0 1px 1px 0 rgba(0, 28, 36, 0.3), 1px 1px 1px 0 rgba(0, 28, 36, 0.15), -1px 1px 1px 0 rgba(0, 28, 36, 0.15)',
				'aws': '0 4px 4px 0 rgba(0, 28, 36, 0.5)',
				'aws-md': '0 4px 20px 1px rgba(0, 28, 36, 0.1), 0 1px 4px 0 rgba(0, 28, 36, 0.16)',
				'aws-lg': '0 12px 24px 0 rgba(0, 28, 36, 0.12)',
				'aws-xl': '0 16px 64px 0 rgba(0, 28, 36, 0.24)',
			},
			fontSize: {
				'xs': ['0.75rem', { lineHeight: '1.45' }],
				'sm': ['0.8125rem', { lineHeight: '1.45' }],
				'base': ['0.875rem', { lineHeight: '1.5' }],
				'lg': ['1rem', { lineHeight: '1.5' }],
				'xl': ['1.125rem', { lineHeight: '1.5' }],
				'2xl': ['1.35rem', { lineHeight: '1.45' }],
				'3xl': ['1.6875rem', { lineHeight: '1.35' }],
				'4xl': ['2rem', { lineHeight: '1.25' }],
				'5xl': ['2.7rem', { lineHeight: '1.15' }],
			},
			colors: {
				gray: scale('gray'),
				blue: scale('blue'),
				red: scale('red'),
				green: scale('green'),
				amber: scale('amber'),
				border: 'hsl(var(--border))',
				input: 'hsl(var(--input))',
				ring: 'hsl(var(--ring))',
				background: 'hsl(var(--background))',
				foreground: 'hsl(var(--foreground))',
				primary: {
					DEFAULT: 'hsl(var(--primary))',
					foreground: 'hsl(var(--primary-foreground))',
					hover: 'hsl(var(--primary-hover))'
				},
				secondary: {
					DEFAULT: 'hsl(var(--secondary))',
					foreground: 'hsl(var(--secondary-foreground))'
				},
				destructive: {
					DEFAULT: 'hsl(var(--destructive))',
					foreground: 'hsl(var(--destructive-foreground))'
				},
				muted: {
					DEFAULT: 'hsl(var(--muted))',
					foreground: 'hsl(var(--muted-foreground))'
				},
				accent: {
					DEFAULT: 'hsl(var(--accent))',
					foreground: 'hsl(var(--accent-foreground))',
					hover: 'hsl(var(--accent-hover))'
				},
				popover: {
					DEFAULT: 'hsl(var(--popover))',
					foreground: 'hsl(var(--popover-foreground))'
				},
				card: {
					DEFAULT: 'hsl(var(--card))',
					foreground: 'hsl(var(--card-foreground))'
				},
				waveform: {
					primary: 'hsl(var(--waveform-primary))',
					secondary: 'hsl(var(--waveform-secondary))'
				},
				saliency: {
					high: 'hsl(var(--saliency-high))',
					medium: 'hsl(var(--saliency-medium))',
					low: 'hsl(var(--saliency-low))'
				},
				panel: {
					background: 'hsl(var(--panel-background))',
					border: 'hsl(var(--panel-border))',
					header: 'hsl(var(--panel-header))'
				},
				sidebar: {
					DEFAULT: 'hsl(var(--sidebar-background))',
					foreground: 'hsl(var(--sidebar-foreground))',
					primary: 'hsl(var(--sidebar-primary))',
					'primary-foreground': 'hsl(var(--sidebar-primary-foreground))',
					accent: 'hsl(var(--sidebar-accent))',
					'accent-foreground': 'hsl(var(--sidebar-accent-foreground))',
					border: 'hsl(var(--sidebar-border))',
					ring: 'hsl(var(--sidebar-ring))'
				}
			},
			borderRadius: {
				lg: 'var(--radius)',
				md: 'calc(var(--radius) - 2px)',
				sm: 'calc(var(--radius) - 4px)'
			},
			keyframes: {
				'accordion-down': {
					from: {
						height: '0'
					},
					to: {
						height: 'var(--radix-accordion-content-height)'
					}
				},
				'accordion-up': {
					from: {
						height: 'var(--radix-accordion-content-height)'
					},
					to: {
						height: '0'
					}
				}
			},
			animation: {
				'accordion-down': 'accordion-down 0.2s ease-out',
				'accordion-up': 'accordion-up 0.2s ease-out'
			}
		}
	},
	plugins: [tailwindcssAnimate],
} satisfies Config;
