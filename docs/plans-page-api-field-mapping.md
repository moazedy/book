# Plans Page ↔ API Field Mapping

Reference diagrams mapping the HidzoVPN Premium plans UI to the plans-list API response.

## Diagrams

1. [plans-page-api-field-mapping.png](./plans-page-api-field-mapping.png) — Dev (dark) screenshot mapped to fields
2. [plans-page-trial-specialoffer-mapping.png](./plans-page-trial-specialoffer-mapping.png) — Special offer, trial banner, and trial modal

## Core page fields

| UI element | API field |
|---|---|
| Screen title (e.g. Premium / Feel Premium Power) | `pageProperties.title` |
| Feature checklist rows | `pageProperties.items[].content` (order via `index`) |

## Plan card fields (`plans[i]`)

| UI element | API field |
|---|---|
| Plan title (e.g. `12 Months`) | `name` |
| Plan subtitle (e.g. `Mobile Edition Plan`) | `description` |
| Primary price (e.g. `$6.99`) | `displayPricePerDuration` |
| Price unit (e.g. `/month`) | `displayPricePerDurationType` |
| Secondary/total price (e.g. `$72.00`) | `displayTotalPrice` |
| Secondary duration label (e.g. `/year`) | `displayDuration` |
| Save badge text (e.g. `Save 10%`) | `savePercentagePrefixText` + `savePercentage` |
| Selected card / radio state | `isDefault` (initial); selection is local thereafter |
| Billing disclaimer under CTA | `billingCycleText` (of selected plan) |
| Strikethrough / old total (if shown) | `displayBeforeTotalPrice` / `beforeTotalPrice` |

## CTA & trial

| UI element | API field / logic |
|---|---|
| CTA = `Upgrade Now` | `eligibleForTrial === false` |
| CTA = `Try for …` | `eligibleForTrial === true` |
| “See how the N-day trial works” link | shown when `eligibleForTrial === true` |
| Trial length `N` | `trialDays` (UI) / `stripeTrialDays` (Stripe) |
| Modal timeline Day 1 / Day N-2 / Day N | derived from `trialDays` |
| Modal “then X per month” | selected plan `displayPricePerDuration` + `displayPricePerDurationType` |

## Special offer banner (`plans[i].specialOffer`)

Shown when `specialOffer` is non-null (null in current Dev sample).

| UI element | API field |
|---|---|
| Banner headline | `specialOffer.title` |
| Banner subtext (e.g. Expires in) | `specialOffer.subtitle` |
| Countdown `HH:MM:SS` | `specialOffer.remainingSeconds` |
| Banner icon/image | `specialOffer.imageId` |
| Which plan the offer targets | `specialOffer.planId` |

## Not rendered on the plans cards (but present in response)

These are typically used for purchase/checkout, not the plans list layout:

`id`, `planDetailsId`, `appleSkuId`, `playSkuId`, `stripeSkuId`, `totalPrice`, `pricePerDuration`, `durationCount`, `durationType`, `maxConnections`, `serversCount`, `protocols`, `longDescription`, `index`, `total`
