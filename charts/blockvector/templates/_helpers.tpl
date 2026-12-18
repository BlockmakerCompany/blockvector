{{/*
charts/blockvector/templates/_helpers.tpl - naming, labels, shared env helpers
*/}}

{{/* Chart name, possibly release-qualified */}}
{{- define "blockvector.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "blockvector.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "blockvector.labels" -}}
app.kubernetes.io/name: {{ include "blockvector.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/component: engine
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 }}
{{- end -}}

{{- define "blockvector.selectorLabels" -}}
app.kubernetes.io/name: {{ include "blockvector.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{/* Effective PubSub endpoint: explicit address wins over the local add-on. */}}
{{- define "blockvector.pubsubAddr" -}}
{{- if .Values.telemetry.pubsubAddress -}}
{{- .Values.telemetry.pubsubAddress -}}
{{- else if .Values.pubsub.enabled -}}
{{- printf "%s-pubsub:%v" (include "blockvector.fullname" .) .Values.pubsub.service.port -}}
{{- end -}}
{{- end -}}

{{/* Is a Concrete slab mounted in this pod? */}}
{{- define "blockvector.concreteMounted" -}}
{{- if or .Values.concrete.enabled .Values.concrete.dataPlane.enabled -}}true{{- end -}}
{{- end -}}
