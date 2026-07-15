# Cloud Shield — Enterprise Operations Guide

## Pricing

Cloud Shield Enterprise list price is $120 per node per month.
The SMB tier is priced at $80 per node per month.
Annual prepay receives a 12 percent discount through Deal Desk.
Data Fabric Enterprise is priced at $220 per TB of ingest.

## Accounts

Northstar Manufacturing is an Enterprise account in North America.
The champion is Priya Nair, who reports to the CIO.
Northstar has already deployed Cloud Shield on 240 nodes.
There is an open Data Fabric opportunity valued at approximately $420,000.

Helios Energy is an EMEA Enterprise account.
Helios requires a signed DPA before any production data processing.
Legal Hold can freeze Helios audit logs during an investigation.

## Reliability

Enterprise SLA commits to 99.9 percent monthly uptime.
Credits apply at 10 percent of the monthly fee for each 0.1 percent below target.
SEV-1 response target is 15 minutes.
SEV-2 is opened when API latency p95 exceeds 800ms for five continuous minutes.
First mitigation for SEV-2 is Cloud Shield failover to read replicas.

## Compliance

Platform Plus retains audit logs for 365 days.
SMB retains audit logs for 90 days.
Legal Hold overrides retention deletion until counsel releases the hold.
EMEA customers must execute a DPA addendum before production processing.

## Observability

Observability Suite attaches as an Enterprise add-on.
It surfaces burn-rate dashboards for SEV-2 latency incidents.
Webhook disable is recommended during cascading retries.
